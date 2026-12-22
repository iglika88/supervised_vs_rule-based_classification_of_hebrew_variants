#!/usr/bin/env python3
"""Rule-based classification of Ancient Hebrew textual variants.

The rule engine accepts aligned readings and their morphological analyses.
CollationManager retrieves passages and analyses through an injectable data
provider; APIClient implements the Qumran-Digital HTTP interface. BEReshiT
semantic scoring uses a local checkpoint, loaded in a separate worker.

See README.md for configuration and evaluation scope.
"""
import atexit
import contextlib
from pathlib import Path
import importlib.util
import json
import os
import re
import subprocess
import sys
import numpy as np

# ===== BEReshiT model and original numerical protocol =====
DISTANCE_THRESHOLD = 0.46
NEGATION_THRESHOLD = 0.004
SEMANTIC_COLUMNS = [
    "bereshit_word_1", "bereshit_word_2", "bereshit_cosine_distance",
    "bereshit_prob_lo_AB", "bereshit_prob_lo_BA", "bereshit_mean_prob_lo",
    "bereshit_decision",
]


def normalise_hebrew(word):
    # Normalize to Hebrew letters only.
    return re.sub(r"[^\u05D0-\u05EA]", "", str(word))


def true_flag(series):
    return series.astype(str).str.strip().str.lower().eq("true")


class BEReshiTSemantics:
    """Load one masked language model; reuse its encoder for all embeddings."""
    def __init__(self, model_dir):
        import torch
        import torch.nn.functional as F
        import transformers
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch, self.F = torch, F
        self.device = torch.device("cpu")
        self.model = AutoModelForMaskedLM.from_pretrained(
            str(model_dir), local_files_only=True
        ).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True
        )
        self.encoder = self.model.base_model
        lo_tokens = self.tokenizer.encode("לא", add_special_tokens=False)
        if len(lo_tokens) != 1 or self.tokenizer.mask_token_id is None:
            raise RuntimeError("The tokenizer does not reproduce the original single-token לא/mask setup.")
        self.lo_id = lo_tokens[0]
        if self.lo_id == self.tokenizer.unk_token_id:
            raise RuntimeError("לא was encoded as the unknown token.")
        self.embeddings = {}
        self.negation_cache = {}
        print("PyTorch:", torch.__version__, "| Transformers:", transformers.__version__, flush=True)
        print("Model:", type(self.model).__name__, "| Encoder:", type(self.encoder).__name__,
              "| Tokenizer:", type(self.tokenizer).__name__, flush=True)
        print("Tokenisation of לא:", self.tokenizer.tokenize("לא"), flush=True)

    def get_embeddings(self, words):
        # Embedding pooling: final hidden layer, non-special and non-pad
        # positions only, mean pooling, then L2 normalisation.
        with self.torch.inference_mode():
            inputs = self.tokenizer(
                words, padding=True, truncation=True, return_tensors="pt",
                return_special_tokens_mask=True
            )
            special_mask = inputs.pop("special_tokens_mask").to(self.device)
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            hidden = self.encoder(**inputs).last_hidden_state
            mask = (inputs["attention_mask"].bool() & ~special_mask.bool()).unsqueeze(-1)
            embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return self.F.normalize(embeddings, p=2, dim=1)

    def cache_embeddings(self, words, batch_size=32):
        missing = sorted(set(words) - set(self.embeddings))
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            embeddings = self.get_embeddings(batch).cpu().numpy()
            self.embeddings.update(zip(batch, embeddings))

    def cosine_distance(self, a, b):
        self.cache_embeddings([a, b])
        similarity = np.clip(np.dot(self.embeddings[a], self.embeddings[b]), -1, 1)
        return float(1 - similarity)

    def negation_probability(self, a, b):
        # Masked-token prompt and probability calculation.
        key = (a, b)
        if key not in self.negation_cache:
            with self.torch.inference_mode():
                text = f"{a} ו{self.tokenizer.mask_token} {b}"
                inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
                mask_positions = (inputs["input_ids"] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)
                if len(mask_positions[0]) != 1:
                    raise RuntimeError(f"Expected exactly one mask in {text!r}")
                logits = self.model(**inputs).logits
                probabilities = self.torch.softmax(logits[mask_positions], dim=-1)
                self.negation_cache[key] = probabilities[0, self.lo_id].item()
        return self.negation_cache[key]

    def score(self, a, b):
        distance = self.cosine_distance(a, b)
        ab = self.negation_probability(a, b)
        ba = self.negation_probability(b, a)
        return distance, ab, ba, (ab + ba) / 2


def sanity_check(scorer):
    """Validate the local model against reference scores, not gold test labels."""
    pairs = [
        ("שלום", "שלום", 0.0000), ("איש", "אנוש", 0.5278),
        ("טוב", "רע", 0.2931), ("מלך", "מלכים", 0.3042),
        ("מלך", "לחם", 0.5003),
    ]
    failed = []
    print("\nEMBEDDING REPRODUCIBILITY CHECK")
    scorer.cache_embeddings([word for a,b,_ in pairs for word in (a,b)])
    for a,b,expected in pairs:
        actual = scorer.cosine_distance(a,b)
        print(f"{a} / {b}: distance={actual:.4f}; reference={expected:.4f}")
        if abs(actual - expected) > 0.002:
            failed.append(f"distance {a}/{b}")
    print("\nNEGATION REPRODUCIBILITY CHECK")
    for a,b,expected in [("נכבד","נקלה",0.0137), ("תעשה","תפעל",0.1481)]:
        ab = scorer.negation_probability(a,b)
        ba = scorer.negation_probability(b,a)
        actual = (ab+ba)/2
        print(f"{a} / {b}: AB={ab:.4f}; BA={ba:.4f}; mean={actual:.4f}; reference={expected:.4f}")
        if abs(actual - expected) > 0.001:
            failed.append(f"negation {a}/{b}")
    if failed:
        raise RuntimeError("Model reproducibility check failed: " + ", ".join(failed) +
                           ". Check original tokenizer/model loading before using thresholds.")
    print("Reproducibility checks passed.", flush=True)


# ===== Reuse one model process even if the API venv has no torch =====
def _model_directory():
    explicit = os.environ.get("BERESHIT_MODEL_DIR")
    if not explicit:
        raise RuntimeError("Set BERESHIT_MODEL_DIR to the local model directory.")
    path = Path(explicit).expanduser().resolve()
    if not (path / "config.json").is_file() or not (path / "model.safetensors").is_file():
        raise FileNotFoundError("Expected config.json and model.safetensors in BERESHIT_MODEL_DIR.")
    return path


def _semantic_python(model_dir):
    explicit = os.environ.get("BERESHIT_PYTHON")
    if explicit:
        path = Path(explicit).expanduser().absolute()
        if not path.is_file():
            raise FileNotFoundError("BERESHIT_PYTHON does not point to an interpreter.")
        return path
    if all(importlib.util.find_spec(pkg) is not None
           for pkg in ("torch", "transformers")):
        return Path(sys.executable).absolute()
    raise RuntimeError("Install torch and transformers or set BERESHIT_PYTHON.")


def _score_many(scorer, pairs):
    if not pairs:
        return []
    scorer.cache_embeddings([word for pair in pairs for word in pair])
    results = [scorer.score(a, b) for a, b in pairs]
    if any(len(r) != 4 or not all(np.isfinite(v) for v in r) for r in results):
        raise ValueError("Non-finite or incomplete BEReshiT scores.")
    return results


def _worker(model_dir):
    """JSON-lines protocol. All model/logging output goes to stderr."""
    protocol = sys.stdout
    def reply(message):
        print(json.dumps(message, ensure_ascii=False, allow_nan=False),
              file=protocol, flush=True)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            scorer = BEReshiTSemantics(model_dir)
            sanity_check(scorer)
        reply({"ok": True})
    except Exception as exc:
        reply({"ok": False, "error": repr(exc)})
        return 1
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("close"):
                return 0
            with contextlib.redirect_stdout(sys.stderr):
                result = _score_many(scorer, request["pairs"])
            reply({"ok": True, "scores": result})
        except Exception as exc:
            reply({"ok": False, "error": repr(exc)})
    return 0


class _RemoteBEReshiT:
    def __init__(self, python, model_dir):
        self.process = subprocess.Popen(
            [str(python), "-X", "utf8", "-u", str(Path(__file__).resolve()),
             "--bereshit-worker", str(model_dir)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            encoding="utf-8", text=True, bufsize=1,
        )
        atexit.register(self.close)
        try:
            self._read_reply()
        except Exception:
            self.close()
            raise

    def _read_reply(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("BEReshiT worker exited without a response. "
                               "See the model diagnostics above.")
        message = json.loads(line)
        if not message.get("ok"):
            raise RuntimeError("BEReshiT worker: " + message.get("error", "unknown error"))
        return message

    def score_many(self, pairs):
        self.process.stdin.write(json.dumps({"pairs": pairs}, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        return self._read_reply()["scores"]

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"close": true}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None and not stream.closed:
                stream.close()


_BERESHIT_SCORER = None


def get_bereshit_scorer():
    """Lazy singleton; loading the model is unnecessary for non-lexical pairs."""
    global _BERESHIT_SCORER
    if _BERESHIT_SCORER is None:
        model_dir = _model_directory()
        python = _semantic_python(model_dir)
        print("BEReshiT model:", model_dir, flush=True)
        print("BEReshiT Python:", python, flush=True)
        # Always use the worker. This also keeps ML dependencies isolated
        # and guarantees that only one model is loaded across passages.
        _BERESHIT_SCORER = _RemoteBEReshiT(python, model_dir)
    return _BERESHIT_SCORER


# Worker/check entry points run BEFORE the API imports. The ML venv does
# not need requests, collatex or the manuscript API package.
if __name__ == "__main__" and sys.argv[1:2] == ["--bereshit-worker"]:
    sys.exit(_worker(Path(sys.argv[2])))
if __name__ == "__main__" and sys.argv[1:2] == ["--bereshit-check"]:
    get_bereshit_scorer()
    print("Integrated BEReshiT check passed.", flush=True)
    sys.exit(0)


import pandas as pd
import unicodedata
from urllib.parse import quote
from typing import List

PARALLELS_LIST_ENDPOINT = "/parallels/list"

morph_fields = [
    'lemma', 'word_class', 'short_definition_de', 'root_designation',
    'verb_stem', 'verb_tense', 'person', 'gender', 'number',
    'state', 'augment', 'suffix_person', 'suffix_gender', 'suffix_number'
]

# —— Variant subcategories ——
morphological_subs = [
    'Determination', 'Orthographical', 'Coordination',
    'Preposition', 'Singular/Plural', 'Masculine/Feminine',
    'Suffixed Pronoun', 'Grammatical'
]

lexical_subs = [
    'Letter Interchange', 'Metathesis', 'Phonetic Affinity',
    'Synonym', 'Antonym'
]
class APIClient:
    """Qumran-Digital data adapter; substitute another provider with these methods.

    get_parallel returns {witness_id: passage_text}; list_parallels returns
    records containing manuscript, column and line; fetch_morph returns
    analyses ordered by position.sequence_in_line, with morphological_analysis
    entries containing the fields mapped by build_morph_map_multi.
    """
    def __init__(self, base_url):
        import requests
        if not base_url:
            raise ValueError("An API base URL must be supplied.")
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def get_columns(self, ms):
        url = f"{self.base_url}/manuscript/{ms}/attributes/column"
        r = self.session.get(url, headers={"accept": "application/json"}, timeout=60)
        return r.json().get(ms, {}).get('column', []) if r.status_code == 200 else []

    def get_parallel(self, m1, m2, col, line):
        url = f"{self.base_url}/parallels/{m1}/{col}/{line}"
        r = self.session.get(url, headers={"accept": "application/json"}, timeout=60)
        return r.json() if r.status_code == 200 else {}

    def fetch_morph(self, token, ms, col, line):
        url = (
            f"{self.base_url}/lexicometric/"
            f"{quote(token, safe='')}?manuscript={ms}&column={col}&line={line}"
        )
        r = self.session.get(url, headers={"accept": "application/json"}, timeout=60)
        return r.json() if r.status_code == 200 else {}

    def list_parallels(self, tradition, chapter, verse):
        url = f"{self.base_url}{PARALLELS_LIST_ENDPOINT}"
        r = self.session.get(
            url,
            params={'tradition':tradition,'chapter':chapter,'verse':verse},
            headers={"accept":"application/json"}, timeout=60
        )
        return r.json().get('parallels', []) if r.status_code == 200 else []

# Reconstruction and diacritic symbols
RECONSTRUCTION_SYMBOLS = {
    "reconstructed_start": "[",  "reconstructed_end": "]",
    "character_remains": "֯", "vacat": "_", "missing_letter": "־",
    "addition_start": "{", "addition_end": "}",
    "omission_start": ["⟨", "<", "‹"], "omission_end": ["⟩", ">", "›"],
    "missing": "^", "conjecture": "!", "unreadable": ["○", "?"],
    "corrected_start": "«", "corrected_end": "»",
    "original_start": "⟦", "original_end": "⟧",
    "note_start": "⊢", "note_end": "⊣"
}
CHARACTER_REMAINS_SYMBOLS = {"֯", "֟", "̊"}

DIACRITIC_MARKS = {
    "a_vowel": ["ֲ", "ֳ", "ַ", "ָ"],
    "e_vowel": ["ְ", "ֵ", "ֶ", "ֱֶ", "בֵ", "בְ"],
    "i_vowel": ["ִ"],
    "o_vowel": ["ֹ"],
    "u_vowel": ["ֻ"],
    "dagesh": ["ּ"]
}
# Text preprocessing class
class TextProcessor:
    @staticmethod
    def remove_niqqud(text):
        return ''.join(c for c in text if not unicodedata.category(c).startswith('Mn'))
    @staticmethod
    def normalize_spaces(text):
        return ' '.join(text.split())
    @classmethod
    def preprocess(cls, text, reconstructed=True):
        text = re.sub(r'\(.*?\)', '', text, flags=re.DOTALL)
        text = text.replace('+','')
        text = text.replace('׃', '')
        text = text.replace('___', '')
        return cls._preprocess_reconstructed(text) if reconstructed else cls._preprocess_clean(text)
    @classmethod
    def _preprocess_reconstructed(cls, text):
        symbol_indices = {k:[] for k in RECONSTRUCTION_SYMBOLS}
        symbol_indices['character_remains'] = []
        for k in DIACRITIC_MARKS: symbol_indices[k]=[]
        clean_chars, i = [], 0
        while i < len(text):
            c = text[i]
            if c in CHARACTER_REMAINS_SYMBOLS:
                symbol_indices['character_remains'].append(i); i+=1; continue
            matched=False
            for k, syms in RECONSTRUCTION_SYMBOLS.items():
                if (isinstance(syms,list) and c in syms) or c==syms:
                    symbol_indices[k].append(i); matched=True; break
            if matched: i+=1; continue
            multi=False
            for k, pats in DIACRITIC_MARKS.items():
                for pat in pats:
                    if text.startswith(pat,i):
                        symbol_indices[k].append(i)
                        i+=len(pat); multi=True; break
                if multi: break
            if multi: continue
            clean_chars.append(c); i+=1
        clean = ''.join(clean_chars)
        clean = cls.remove_niqqud(clean)
        clean = cls.normalize_spaces(clean)
        return clean, {k:';'.join(map(str,v)) for k,v in symbol_indices.items()}
    @classmethod
    def _preprocess_clean(cls, text):
        symbol_indices={k:[] for k in DIACRITIC_MARKS}
        paired={}
        for pk in ['reconstructed','addition','omission','corrected','original','note']:
            s = RECONSTRUCTION_SYMBOLS.get(pk+'_start'); e = RECONSTRUCTION_SYMBOLS.get(pk+'_end')
            if s and e:
                ss = s if isinstance(s,list) else [s]
                ee = e if isinstance(e,list) else [e]
                for st in ss: paired[st]=ee
        closing={c for ends in paired.values() for c in ends}
        nonpaired=[v for k,v in RECONSTRUCTION_SYMBOLS.items() if not k.endswith('_start') and not k.endswith('_end')]
        clean_chars,i=[],0
        while i<len(text):
            c=text[i]
            if c in closing: clean_chars=[]; i+=1; continue
            if c in paired:
                ends=paired[c]; i+=1
                while i<len(text) and text[i] not in ends: i+=1
                if i<len(text) and text[i] in ends: i+=1
                continue
            if c in nonpaired or c in CHARACTER_REMAINS_SYMBOLS: i+=1; continue
            multi=False
            for k,pats in DIACRITIC_MARKS.items():
                for pat in pats:
                    if text.startswith(pat,i): symbol_indices[k].append(i); i+=len(pat); multi=True; break
                if multi: break
            if multi: continue
            clean_chars.append(c); i+=1
        clean=''.join(clean_chars)
        clean=cls.remove_niqqud(clean)
        clean=cls.normalize_spaces(clean)
        return clean, {k:';'.join(map(str,v)) for k,v in symbol_indices.items()}
# —— morphology translation maps ——
word_class_map = {
    'adverbiale Partikel': 'adverbial particle',
    'Buchstabe': 'letter',
    'Demonstrativpronomen c. pl.': 'demonstrative pronoun, common pl',
    'Demonstrativpronomen c. sg.': 'demonstrative pronoun, common sg',
    'Demonstrativpronomen f. pl.': 'demonstrative pronoun, fem pl',
    'Demonstrativpronomen f. sg.': 'demonstrative pronoun, fem sg',
    'Demonstrativpronomen m. pl.': 'demonstrative pronoun, masc pl',
    'Demonstrativpronomen m. sg.': 'demonstrative pronoun, masc sg',
    'Fragepartikel': 'question particle',
    'Fragepronomen, Ort': 'question pronoun, place',
    'Fragepronomen, Person': 'question pronoun, person',
    'Fragepronomen, Sache': 'question pronoun, thing',
    'Gebietsname': 'name of region',
    'Göttername': 'name of god',
    'Konjunktion': 'conjunction',
    'Präposition': 'preposition',
    'Nomen': 'noun',
    'Nomen maskulinum': 'noun, masc',
    'Nomen femininum': 'noun, fem',
    'Objektmarker (nota accusativa)': 'object marker',
    'Ortsname': 'name of place',
    'Personalpronomen 1. c. pl.': 'personal pronoun, 1 common pl',
    'Personalpronomen 1. c. sg.': 'personal pronoun, 1 common sg',
    'Personalpronomen 1. f. pl.': 'personal pronoun, 1 fem pl',
    'Personalpronomen 1. f. sg.': 'personal pronoun, 1 fem sg',
    'Personalpronomen 1. m. pl.': 'personal pronoun, 1 masc pl',
    'Personalpronomen 1. m. sg.': 'personal pronoun, 1 masc sg',
    'Personalpronomen 2. c. pl.': 'personal pronoun, 2 common pl',
    'Personalpronomen 2. c. sg.': 'personal pronoun, 2 common sg',
    'Personalpronomen 2. f. pl.': 'personal pronoun, 2 fem pl',
    'Personalpronomen 2. f. sg.': 'personal pronoun, 2 fem sg',
    'Personalpronomen 2. m. pl.': 'personal pronoun, 2 masc pl',
    'Personalpronomen 2. m. sg.': 'personal pronoun, 2 masc sg',
    'Personalpronomen 3. c. pl.': 'personal pronoun, 3 common pl',
    'Personalpronomen 3. c. sg.': 'personal pronoun, 3 common sg',
    'Personalpronomen 3. f. pl.': 'personal pronoun, 3 fem pl',
    'Personalpronomen 3. f. sg.': 'personal pronoun, 3 fem sg',
    'Personalpronomen 3. m. pl.': 'personal pronoun, 3 masc pl',
    'Personalpronomen 3. m. sg.': 'personal pronoun, 3 masc sg',
    'Personenname': 'name of person',
    'Relativpartikel': 'relative particle',
    'Verbalwurzel': 'verb',
    'Volksname': 'name of group'
}
verb_tense_map = {
    'Imperativ': 'imperative',
    'Imperfekt': 'imperfect',
    'Imperfekt consecutivus': 'consecutive imperfect',
    'Infinitiv constructus': 'infinitive construct',
    'Partizip': 'participle',
    'Perfekt': 'perfect'
}
person_map = {'1. Person': '1', '2. Person': '2', '3. Person': '3'}
suffix_person_map = person_map.copy()
gender_map = {'communis': 'commun', 'femininum': 'fem', 'maskulinum': 'masc'}
suffix_gender_map = gender_map.copy()
state_map = {'absolutus': 'absolute', 'constructus': 'construct', 'determinatus': 'definite'}
suffix_number_map = {'singularis': 'sg', 'pluralis': 'pl'}
# —— helper to build morphological map ——
def build_morph_map_multi(client, tokens, ms, chapvers):
    inst_map = {}
    null_entry = {fld: 'null' for fld in morph_fields}
    for tok in tokens:
        clean_tok = TextProcessor.preprocess(tok, True)[0]
        if clean_tok in inst_map:
            continue
        all_insts = []
        for c, v in chapvers:
            if not c or not v:
                continue
            resp = client.fetch_morph(tok, ms, c, v)
            entries = []
            if isinstance(resp, list):
                entries = resp
            elif isinstance(resp, dict):
                if all(isinstance(val, list) for val in resp.values()):
                    for lst in resp.values():
                        entries.extend(lst)
                else:
                    entries = [resp]
            entries = sorted(entries, key=lambda e: e.get('position', {}).get('sequence_in_line', 0))
            for e in entries:
                ana = e.get('morphological_analysis', {})
                seen = set()
                infos = []
                for _, d in ana.items():
                    raw_wc = word_class_map.get(d.get('word_class', 'null'), d.get('word_class', 'null'))
                    wc = raw_wc.lower()
                    info = {
                        'lemma': str(d.get('lemma') or 'null'),
                        'word_class': wc,
                        'short_definition_de': (
                            d.get('short_definition') if d.get('short_definition') not in (None, '[not. acc.]') else 'null'
                        ),
                        'root_designation': str(d.get('root_designation') or 'null'),
                        'verb_stem': (d.get('verb_stem') or 'null').replace(' (Hebr.)', ''),
                        'verb_tense': verb_tense_map.get(d.get('verb_tense', 'null'), d.get('verb_tense', 'null')),
                        'person': person_map.get(d.get('person', 'null'), d.get('person', 'null')),
                        'gender': gender_map.get(d.get('gender', 'null'), d.get('gender', 'null')),
                        'number': suffix_number_map.get(d.get('number', 'null'), d.get('number', 'null')),
                        'state': state_map.get(d.get('state', 'null'), d.get('state', 'null')),
                        'augment': str(d.get('augment') or 'null'),
                        'suffix_person': suffix_person_map.get(d.get('suffix_person', 'null'), d.get('suffix_person', 'null')),
                        'suffix_gender': suffix_gender_map.get(d.get('suffix_gender', 'null'), d.get('suffix_gender', 'null')),
                        'suffix_number': suffix_number_map.get(d.get('suffix_number', 'null'), d.get('suffix_number', 'null'))
                    }
                    key = tuple(info.values())
                    if key not in seen:
                        seen.add(key)
                        infos.append(info)
                if infos:
                    all_insts.append({'infos': infos, 'chap': c, 'ver': v})
        if not all_insts and chapvers:
            c0, v0 = chapvers[0]
            all_insts = [{'infos': [null_entry], 'chap': c0, 'ver': v0}]
        inst_map[clean_tok] = all_insts
    return inst_map
# ===== Integrated semantic rule (called after existing category precedence) =====
def apply_bereshit_rules(df, raw_df, m1, m2, reconstructed,
                         enabled=True, scorer=None):
    """Apply the historical BEReshiT extension at physical alignment-column level.

    raw_df is the original, unmodified dataframe before final-form folding.
    Where available, raw_mapping_1 / raw_mapping_2 contain the same explicit
    mapping status as the evaluation pipeline. Older callers do not carry
    those fields; in that case, verify the surface-to-cleaned correspondence
    using the original TextProcessor before scoring.
    """
    for c in SEMANTIC_COLUMNS:
        df[c] = "" if c.endswith(("word_1", "word_2", "decision")) else np.nan
    df["bereshit_decision"] = "not_candidate"
    if not enabled or os.environ.get("BERESHIT_ENABLED", "1").strip().lower() in (
            "0", "false", "no", "off"):
        df["bereshit_decision"] = "disabled"
        return df

    keys = [f"Chapter_{m1}", f"Verse_{m1}", "Word"]
    valid = []
    for _, group in df.groupby(keys, sort=False):
        idxs = group.index
        lexical_rows = idxs[true_flag(group["LEXICAL"])]
        if len(lexical_rows) == 0:
            continue
        # Do not look at the gold labels. Eligibility is based on the union of
        # predictions across ALL morphological alternatives for this column.
        if any(true_flag(group[sub]).any() for sub in lexical_subs):
            continue

        first = idxs[0]
        words = []
        for side, witness in ((1, m1), (2, m2)):
            raw = raw_df.at[first, f"{witness}_orig"]
            clean = raw_df.at[first, witness]
            status_col = f"raw_mapping_{side}"
            if status_col in raw_df.columns and raw_df.at[first, status_col] != "mapped":
                break
            if not isinstance(raw, str) or not normalise_hebrew(raw):
                break
            if status_col not in raw_df.columns:
                if TextProcessor.preprocess(raw, reconstructed)[0] != clean:
                    break
            words.append(normalise_hebrew(raw))
        if len(words) != 2:
            df.loc[idxs, "bereshit_decision"] = "no_valid_readings"
            continue
        valid.append((idxs, lexical_rows[0], tuple(words)))

    if not valid:
        return df
    scorer = scorer if scorer is not None else get_bereshit_scorer()
    pairs = [p for _, _, p in valid]
    scores = (scorer.score_many(pairs) if hasattr(scorer, "score_many")
              else _score_many(scorer, pairs))
    if len(scores) != len(valid):
        raise ValueError("BEReshiT returned the wrong number of alignment-column scores.")

    # The original classifier stores certainty values on the first true row.
    # Ensure pandas accepts numeric certainty even if a column inferred string.
    for label in ("Synonym", "Antonym"):
        df["certainty_" + label] = df["certainty_" + label].astype(object)
    for (idxs, first_lex, (a, b)), values in zip(valid, scores):
        if len(values) != 4 or not all(np.isfinite(v) for v in values):
            raise ValueError(f"Invalid BEReshiT scores for {a} / {b}")
        distance, ab, ba, mean = map(float, values)
        decision = ("distance_above_threshold" if distance > DISTANCE_THRESHOLD else
                    "Antonym" if mean >= NEGATION_THRESHOLD else "Synonym")
        for column, value in zip(SEMANTIC_COLUMNS, (a, b, distance, ab, ba, mean, decision)):
            df.loc[idxs, column] = value
        if decision in ("Synonym", "Antonym"):
            df.at[first_lex, decision] = True
            df.at[first_lex, "certainty_" + decision] = 0

    return df


class VariantClassifier:
    def __init__(self, df: pd.DataFrame, m1: str, m2: str, reconstructed: bool,
                 orig1: List[str], orig2: List[str], *,
                 use_bereshit: bool = True):
        self.df = df
        self.m1 = m1
        self.m2 = m2
        self.recon = reconstructed
        self.orig1 = orig1
        self.orig2 = orig2
        self.use_bereshit = use_bereshit

    def _sort_key(self, key_tuple):
        """
        Try to convert each element of the grouping key to int;
        on failure, fall back to the original string.
        """
        out = []
        for x in key_tuple:
            try:
                out.append(int(x))
            except (ValueError, TypeError):
                out.append(str(x))
        return tuple(out)


    def classify(self) -> pd.DataFrame:
        df = self.df.copy()
        morph_lex_mask = pd.Series(False, index=df.index)
        m1, m2 = self.m1, self.m2
        o1, o2 = f'{m1}_orig', f'{m2}_orig'


        # —— normalize final‐form Hebrew letters ——
        sofit_map = str.maketrans({
            'ך':'כ',
            'ם':'מ',
            'ן':'נ',
            'ף':'פ',
            'ץ':'צ'
        })
        # apply to both the working columns (t1/t2) and the originals used elsewhere
        df[m1] = df[m1].str.translate(sofit_map)
        df[m2] = df[m2].str.translate(sofit_map)
        df[f'{m1}_orig'] = df[f'{m1}_orig'].str.translate(sofit_map)
        df[f'{m2}_orig'] = df[f'{m2}_orig'].str.translate(sofit_map)


        # ————— UNCLASSIFIABLE (depth-based) —————
        unid_mask = []
        depth = 0
        nested = False

        for curr1, curr2 in zip(self.orig1, self.orig2):
            combined = curr1 + curr2
            opens  = combined.count('[')
            closes = combined.count(']')

            # detect a nested open if we see '[' while still inside one
            if opens > 0 and depth > 0:
                nested = True

            # mark unclassifiable if any bracket appears or we’re still “open”
            mask = bool(
                opens or closes
                or '^' in combined
                or '!' in combined
                or depth > 0
            )
            unid_mask.append(mask)

            # update depth normally
            depth = max(0, depth + opens - closes)

            # if we just saw a closing and there was a nested open, close everything
            if closes > 0 and nested:
                depth = 0
                nested = False

        df['UNCLASSIFIABLE'] = unid_mask
        df['UNCLASSIFIABLE'] = df['UNCLASSIFIABLE'] == True
        df['certainty_UNCLASSIFIABLE'] = ''
        df.loc[df['UNCLASSIFIABLE'], 'certainty_UNCLASSIFIABLE'] = 1

        # clear all other flags when unclassifiable
        all_cats = (
            ['SAME','PLUS/MINUS','INVERSION','MORPHOLOGICAL','LEXICAL']
            + morphological_subs + lexical_subs
        )
        for cat in all_cats:
            df.loc[df['UNCLASSIFIABLE'], cat] = False
            df.loc[df['UNCLASSIFIABLE'], f'certainty_{cat}'] = ''


        # —— SAME ——
        df['SAME'] = False
        df['certainty_SAME'] = ''
        # Compare normalized tokens after folding final-form letters.
        same_mask = (
            ~df['UNCLASSIFIABLE']
            & df[m1].fillna('').eq(df[m2].fillna(''))
        )
        df.loc[same_mask, 'SAME'] = True
        df.loc[same_mask, 'certainty_SAME'] = 1


        # — enforce SAME supremacy: no other variant or subcat may override —
        final_cats = ['PLUS/MINUS','INVERSION','MORPHOLOGICAL','LEXICAL'] \
                     + morphological_subs + lexical_subs

        # clear all in one go, no need for an explicit loop
        df.loc[df['SAME'], final_cats] = False
        df.loc[df['SAME'], [f'certainty_{c}' for c in final_cats]] = ''
        cont = ~df['UNCLASSIFIABLE'] & ~df['SAME']


        # —— PLUS/MINUS ——
        df['PLUS/MINUS'] = False
        df['certainty_PLUS/MINUS'] = ''
        empty1 = df[o1].isna() | df[o1].eq('') | df[o1].eq('null')
        empty2 = df[o2].isna() | df[o2].eq('') | df[o2].eq('null')
        pm_mask = cont & (empty1 | empty2)
        df.loc[pm_mask, 'PLUS/MINUS'] = True
        df.loc[pm_mask, 'certainty_PLUS/MINUS'] = 1


        # —— INVERSION ——
        df['INVERSION'] = False
        df['certainty_INVERSION'] = ''

        def is_inv(i):
            w1, w2 = df.at[i, m1], df.at[i, m2]
            # scan a window of ±5 rows for swapped readings
            for j in range(max(0, i-5), min(len(df), i+6)):
                if j == i:
                    continue
                a1, a2 = df.at[j, m1], df.at[j, m2]

                # exact swap
                if a1 == w2 and a2 == w1:
                    return True

                # swap after stripping leading 'ו'
                norm = lambda x: x[1:] if isinstance(x, str) and x.startswith('ו') else x
                if norm(a1) == norm(w2) and norm(a2) == norm(w1):
                    wc1 = df.at[j, f'word_class_{m1}']
                    wc2 = df.at[j, f'word_class_{m2}']
                    # allow if one side is a conjunction or blank
                    if wc1 in ('', 'conjunction') or wc2 in ('', 'conjunction'):
                        return True

                # insertion/deletion matches
                if w1 == '' and a2 == w2:
                    return True
                if w2 == '' and a1 == w1:
                    return True

            return False

        # 1) compute raw inversion only for continuing rows
        raw_inv = [
            is_inv(i) if cont.iloc[i] else False
            for i in range(len(df))
        ]

        # 2) filter out any case where the two readings are exactly the same
        inv_mask = [
            raw and (df.at[i, m1] != df.at[i, m2])
            for i, raw in enumerate(raw_inv)
        ]

        # apply to DataFrame
        df['INVERSION'] = inv_mask
        # guarantee certainty == 1 on all True rows
        df.loc[df['INVERSION'], 'certainty_INVERSION'] = 1


        # —— MORPHOLOGICAL ——
        # 1) strict morphological match → certainty 1
        excluded = {
            'preposition','relative particle','object marker',
            'negation','conjunction','adverbial particle',
        'letter','question particle','null',''
        }
        lemma1, lemma2 = f'lemma_{m1}', f'lemma_{m2}'
        wc1, wc2     = f'word_class_{m1}', f'word_class_{m2}'

        # initialize
        df['MORPHOLOGICAL'] = False
        df['certainty_MORPHOLOGICAL'] = ''

        # strict‐morph mask: same lemma, same word_class, class ∉ excluded, lemma not null
        strict_mask = (
            cont
            & df[lemma1].eq(df[lemma2])
            & df[wc1].eq(df[wc2])
            & ~df[wc1].isin(excluded)
            & ~df[lemma1].isin(['null', None, ''])
        )
        df.loc[strict_mask, 'MORPHOLOGICAL'] = True
        df.loc[strict_mask, 'certainty_MORPHOLOGICAL'] = 1


        # 3) ensure every TRUE has a certainty
        missing = df['MORPHOLOGICAL'] & df['certainty_MORPHOLOGICAL'].eq('')
        df.loc[missing, 'certainty_MORPHOLOGICAL'] = 0


        # —— INITIALIZE SUBCATEGORIES ——
        # lexical subcats
        for sub in lexical_subs:
            df[sub] = False
            df[f'certainty_{sub}'] = ''
        df['letter_pair'] = ''
        # all other subcats
        other_subs = (
            morphological_subs +
            ['Determination','Orthographical','Coordination','Preposition',
             'Singular/Plural','Masculine/Feminine','Suffixed Pronoun','Grammatical'] +
            ['LEXICAL']
        )
        for sub in other_subs:
            if sub not in df.columns:
                df[sub] = False
                df[f'certainty_{sub}'] = ''

        # helpers
        def norm_mid(s):
            if len(s) <= 2:
                return s
            return s[0] + ''.join(ch for ch in s[1:-1] if ch not in {'ה','ו','י','א'}) + s[-1]
        extra_coord = {'ה','ב','ל','מ','כ','ו'}
        extra_pfx_prep = {'ב','ל','מ','כ'}
        strip_initial = lambda w: w[1:] if w and w[0] in extra_coord else w

        # letter interchange
        letter_pairs = [('ד','ר'),('ב','כ'),('ה','ח'),('ו','ז'),('י','ו'),
                        ('מ','ס'),('נ','ג'),('ע','צ'),('ת','ח'),('ו','נ')]
        def find_letter_pair(a,b):
            if len(a) != len(b):
                return None
            diffs = [(c1,c2) for c1,c2 in zip(a,b) if c1 != c2]
            if len(diffs) != 1:
                return None
            x,y = diffs[0]
            for p,q in letter_pairs:
                if {x,y} == {p,q}:
                    return f'{p}/{q}'
            return None

        # phonetic affinity
        phon_pairs = [('ע','א'),('ס','ש'),('ת','ט'),('ו','ב'),('פ','ב'),('ק','כ')]
        def find_phonetic_pair(a,b):
            if len(a) != len(b):
                return None
            diffs = [(c1,c2) for c1,c2 in zip(a,b) if c1 != c2]
            if len(diffs) != 1:
                return None
            x,y = diffs[0]
            for p,q in phon_pairs:
                if {x,y} == {p,q}:
                    return f'{p}/{q}'
            return None

        df['LEXICAL'] = False
        df['certainty_LEXICAL'] = ''

        # iterate groups
        group_cols = [f'Chapter_{m1}', f'Verse_{m1}', 'Word']
        groups = df.groupby(group_cols)
        keys = sorted(groups.groups.keys(), key=self._sort_key)


        for idx, key in enumerate(keys):
            idxs = groups.groups[key]
            grp = df.loc[idxs]
            t1, t2 = grp.iloc[0][m1], grp.iloc[0][m2]
            gm = grp['MORPHOLOGICAL'].any()
            cont_mask = cont.iloc[idxs[0]]
            core1 = norm_mid(strip_initial(t1))
            core2 = norm_mid(strip_initial(t2))

            if cont_mask:
                # Determination
                state1_def = (grp[f'state_{m1}']=='definite').any()
                state2_def = (grp[f'state_{m2}']=='definite').any()
                cond1 = gm and (state1_def ^ state2_def)
                suf1 = (~grp[f'suffix_person_{m1}'].isin(['','null'])).any()
                suf2 = (~grp[f'suffix_person_{m2}'].isin(['','null'])).any()
                cond2 = gm and (suf1 ^ suf2)
                cons1 = (grp[f'state_{m1}']=='construct').any()
                cons2 = (grp[f'state_{m2}']=='construct').any()
                next_def=False
                if idx+1 < len(keys):
                    nxt=groups.get_group(keys[idx+1])
                    next_def= nxt[f'state_{m1}'].eq('definite').any() or nxt[f'state_{m2}'].eq('definite').any()
                cond3 = gm and (cons1 ^ cons2) and next_def
                only_he = t1.startswith('ה') ^ t2.startswith('ה')
                same_norm = (t1==t2) or (norm_mid(t1)==norm_mid(t2))
                nm_cond = (not gm) and only_he and same_norm
                det = cond1 or cond2 or cond3 or nm_cond
                df.loc[idxs, 'Determination'] = det
                df.loc[idxs, 'certainty_Determination'] = 1 if (gm and det) else (0 if nm_cond else '')


                # —— ORTHOGRAPHICAL ——
                # True if the two readings differ only by orthographic variants

                # 1) morphological case → certainty 1
                diff = (t1 != t2)
                ok = True
                for i2 in idxs:
                    for fld in morph_fields:
                        v1 = df.at[i2, f'{fld}_{m1}']
                        v2 = df.at[i2, f'{fld}_{m2}']
                        if (v1 not in ('','null') or v2 not in ('','null')) and v1 != v2:
                            ok = False
                            break
                    if not ok:
                        break
                orth_m = gm and diff and ok

                # 2) non-morphological case → certainty 0
                #    (a) pure interior-normalization match
                n1, n2 = norm_mid(t1), norm_mid(t2)
                orth_clean = (n1 == n2)

                #    (b) extra‐initial *plus* interior removal actually did something
                extra_coord = {'ה','ב','ל','מ','כ','ו'}
                def prefix_plus_interior(w, other_n):
                    if w and w[0] in extra_coord:
                        stripped = w[1:]
                        core = norm_mid(stripped)
                        # require that stripping + normalization actually removed at least one interior letter
                        if len(stripped) != len(core) and core == other_n:
                            return True
                    return False

                orth_extra = (
                    diff
                    and (
                        prefix_plus_interior(t1, n2)
                        or prefix_plus_interior(t2, n1)
                    )
                )
                orth_nm = (not gm) and (orth_clean or orth_extra)

                # combine & write back
                orth = orth_m or orth_nm
                df.loc[idxs, 'Orthographical'] = orth
                df.loc[idxs, 'certainty_Orthographical'] = 1 if orth_m else (0 if orth_nm else '')


                # —— COORDINATION ——
                # True if one side is a “ו” conjunction (morphological)
                # or if only one word has initial ו and the stems otherwise match (non-morphological)

                # 1) morphological case → certainty 1
                #    does any token in the group have lemma 'ו' & word_class 'conjunction'?
                m1_v = grp[f'lemma_{m1}'].eq('ו') & grp[f'word_class_{m1}'].eq('conjunction')
                m2_v = grp[f'lemma_{m2}'].eq('ו') & grp[f'word_class_{m2}'].eq('conjunction')
                coord_m = gm and (m1_v.any() ^ m2_v.any())

                # 2) non-morphological case → certainty 0 (only if no coord_m)
                prefix1 = isinstance(t1, str) and t1.startswith('ו')
                prefix2 = isinstance(t2, str) and t2.startswith('ו')

                # strip a single initial ו (if present)
                strip_vav = lambda w: w[1:] if isinstance(w, str) and w.startswith('ו') else w

                # direct stem-match after dropping that initial ו
                direct_match = (prefix1 and strip_vav(t1) == t2) or (prefix2 and strip_vav(t2) == t1)

                # or interior-normalization match on those stripped forms
                core1 = norm_mid(prefix1 and strip_vav(t1) or t1)
                core2 = norm_mid(prefix2 and strip_vav(t2) or t2)
                norm_match   = core1 == core2

                coord_nm = (not coord_m) and (prefix1 ^ prefix2) and (direct_match or norm_match)

                # combine & write back
                coord = coord_m or coord_nm
                df.loc[idxs, 'Coordination'] = coord
                df.loc[idxs, 'certainty_Coordination'] = (
                    1 if coord_m else (0 if coord_nm else '')
                )


                # —— PREPOSITION ——
                # True if one side is a preposition morphologically,
                # or if the only difference is an extra initial prefix among ב,ל,מ,כ

                # 1) morphological case → certainty 1
                p1 = grp[f'word_class_{m1}'] == 'preposition'
                p2 = grp[f'word_class_{m2}'] == 'preposition'
                # exactly one side a preposition, or both but with different lemmas
                prep_m = (
                    gm
                    and (
                        p1.any() ^ p2.any()
                        or (
                            p1.any() and p2.any()
                            and set(grp.loc[p1, f'lemma_{m1}']) != set(grp.loc[p2, f'lemma_{m2}'])
                        )
                    )
                )

                # 2) non-morphological case → certainty 0 (only if no prep_m)
                # allowed prefixes
                extra_pfx = {'ב','ל','מ','כ'}
                strip_prefix = lambda w: w[1:] if w and w[0] in extra_pfx else w

                # a) one has an extra initial prefix that, when stripped, makes them match
                cond1 = (
                    isinstance(t1, str) and t1 and t1[0] in extra_pfx and strip_prefix(t1) == t2
                ) or (
                    isinstance(t2, str) and t2 and t2[0] in extra_pfx and strip_prefix(t2) == t1
                )

                # b) both start with different allowed prefixes, and stripping both makes them match
                cond2 = (
                    isinstance(t1, str) and t1 and t1[0] in extra_pfx
                    and isinstance(t2, str) and t2 and t2[0] in extra_pfx
                    and t1[0] != t2[0]
                    and strip_prefix(t1) == strip_prefix(t2)
                )

                # c) “identical” definition: either raw equal or equal under interior-normalization
                n1, n2 = norm_mid(t1), norm_mid(t2)
                identical = (t1 == t2) or (n1 == n2)

                prep_nm = (not prep_m) and (identical) and (cond1 or cond2)

                # combine & write back
                prep = prep_m or prep_nm
                df.loc[idxs, 'Preposition'] = prep
                df.loc[idxs, 'certainty_Preposition'] = (
                    1 if prep_m else (0 if prep_nm else '')
                )


                # Letter Interchange
                pair=find_letter_pair(core1,core2)
                if pair:
                    df.loc[idxs,'Letter Interchange']=True
                    df.loc[idxs,'letter_pair']=pair
                    df.loc[idxs,'certainty_Letter Interchange']=1

                # Phonetic Affinity (historical helper, now assigned as in the
                # phonetic-enabled evaluation baseline: certainty 1).
                phon_pair = find_phonetic_pair(core1, core2)
                if phon_pair:
                    df.loc[idxs, 'Phonetic Affinity'] = True
                    df.loc[idxs, 'letter_pair'] = phon_pair
                    df.loc[idxs, 'certainty_Phonetic Affinity'] = 1


                # ——— METATHESIS ———
                met = False
                if len(core1) == len(core2):
                    # find all positions where they differ
                    diffs = [i for i, (c1, c2) in enumerate(zip(core1, core2)) if c1 != c2]
                    # exactly two positions, and they’re swapped
                    if len(diffs) == 2:
                        i, j = diffs
                        if core1[i] == core2[j] and core1[j] == core2[i]:
                            met = True

                if met:
                    df.loc[idxs, 'Metathesis'] = True
                    df.loc[idxs, 'certainty_Metathesis'] = 1


                # —— LEXICAL ——

                # Morphology‐based: same word_class, non-null/excluded, different lemma
                excluded = {'preposition','relative particle','object marker',
                            'negation','conjunction','adverbial particle',
                            'letter','question particle','', 'null'}

                lemma1, lemma2 = f'lemma_{m1}', f'lemma_{m2}'
                wc1,    wc2    = f'word_class_{m1}', f'word_class_{m2}'

                # find rows where word_class matches, not in excluded, and lemma differs
                morph_lex_mask = (
                    cont
                    & df[wc1].eq(df[wc2])
                    & ~df[wc1].isin(excluded)
                    & (df[lemma1] != df[lemma2])
                    & ~df[lemma1].isin(['null', None])
                    & ~df[lemma2].isin(['null', None])
                )
                df.loc[morph_lex_mask, 'LEXICAL'] = True
                df.loc[morph_lex_mask, 'certainty_LEXICAL'] = 1


                # finally, any TRUE without certainty → assign 0
                missing_cert = df['LEXICAL'] & df['certainty_LEXICAL'].eq('')
                df.loc[missing_cert, 'certainty_LEXICAL'] = 0


                # —— SINGULAR/PLURAL —— (no normalization — test raw strings)
                # 1) Morphological case (certainty 1) only if both sides have number info
                num1 = set(grp[f'number_{m1}'])
                num2 = set(grp[f'number_{m2}'])
                suf1 = set(grp[f'suffix_number_{m1}'])
                suf2 = set(grp[f'suffix_number_{m2}'])
                has_num1 = bool(num1 - {'', 'null'}) or bool(suf1 - {'', 'null'})
                has_num2 = bool(num2 - {'', 'null'}) or bool(suf2 - {'', 'null'})

                if gm and has_num1 and has_num2:
                    morph_sp = (
                        (('sg' in num1 and 'pl' in num2) or ('pl' in num1 and 'sg' in num2))
                        or
                        (('sg' in suf1 and 'pl' in suf2) or ('pl' in suf1 and 'sg' in suf2))
                    )
                else:
                    morph_sp = False

                # 2) No-morphology case (certainty 0): identical except one has final ‭ים or ות‬‬
                raw1, raw2 = t1, t2
                no_morph_sp = (
                    not morph_sp
                    and (
                        (raw1.endswith('ים') and raw1[:-2] == raw2)
                        or (raw2.endswith('ים') and raw2[:-2] == raw1)
                        or (raw1.endswith('ות') and raw1[:-2] == raw2)
                        or (raw2.endswith('ות') and raw2[:-2] == raw1)
                    )
                )

                # 3) Assign back to DataFrame
                df.loc[idxs, 'Singular/Plural'] = morph_sp or no_morph_sp
                df.loc[idxs, 'certainty_Singular/Plural'] = (
                    1 if morph_sp else (0 if no_morph_sp else '')
                )


                # —— MASCULINE/FEMININE ——
                # 1) Morphological gender‐flip (certainty 1)
                #    same lemma OR noun gender‐flip
                lem1, lem2 = f'lemma_{m1}', f'lemma_{m2}'
                wc1,  wc2  = f'word_class_{m1}', f'word_class_{m2}'
                gen1      = df[f'gender_{m1}']
                gen2      = df[f'gender_{m2}']
                suf1      = df[f'suffix_gender_{m1}']
                suf2      = df[f'suffix_gender_{m2}']

                # candidates: either identical lemmas with gender flip, OR noun‐class flip
                mask1 = (
                    (df[lem1] == df[lem2]) &
                    (
                      ((gen1 == 'masc') & (gen2 == 'fem')) |
                      ((gen1 == 'fem')  & (gen2 == 'masc')) |
                      ((suf1 == 'masc') & (suf2 == 'fem')) |
                      ((suf1 == 'fem')  & (suf2 == 'masc'))
                    )
                )
                # OR noun‐class based flip
                mask2 = (
                    (df[wc1] == 'noun, masc') & (df[wc2] == 'noun, fem') |
                    (df[wc1] == 'noun, fem')  & (df[wc2] == 'noun, masc')
                )
                strict_gf = mask1 | mask2

                df['Masculine/Feminine'] = False
                df['certainty_Masculine/Feminine'] = ''

                df.loc[strict_gf, 'Masculine/Feminine'] = True
                df.loc[strict_gf, 'certainty_Masculine/Feminine'] = 1

                # 2) “No‐morphology” pattern test (certainty 0)
                #    identical except for final ים/ות or final ה
                def strip_norm(s):
                    if not isinstance(s, str): return s
                    # strip internal ה,ו,י,א (but not first/last) then normalize spaces
                    core = ''.join(
                      ch for i,ch in enumerate(s)
                      if not (i not in (0,len(s)-1) and ch in {'ה','ו','י','א'})
                    )
                    return core

                base1 = df[m1].str.rstrip('ות')  # this only removes one of ים/ות; see next
                base1 = base1.str.rstrip('ים')
                base2 = df[m2].str.rstrip('ות').str.rstrip('ים')
                mask_np = (
                    ~strict_gf &
                    (
                      (df[m1] == df[m2].str[:-1] + 'ה') |  # one ends in ה
                      (
                        strip_norm(df[m1]).eq(strip_norm(df[m2])) &
                        (
                          df[m1].str.endswith(('ים','ות')) &
                          df[m2].str.endswith(('ים','ות')) &
                          df[m1].str[-2:] != df[m2].str[-2:]
                        )
                      )
                    )
                )
                df.loc[mask_np, 'Masculine/Feminine'] = True
                df.loc[mask_np, 'certainty_Masculine/Feminine'] = 0

                # 3) fill any missing cert for TRUE rows
                miss = df['Masculine/Feminine'] & df['certainty_Masculine/Feminine'].eq('')
                df.loc[miss, 'certainty_Masculine/Feminine'] = 0


                # —— SUFFIXED PRONOUN ——
                # morphological test: one side has a pronoun suffix and the other doesn't,
                # or both have different suffixes in the morph data
                sp1 = {v for v in grp[f'suffix_person_{m1}'] if v not in ('','null',None)}
                sp2 = {v for v in grp[f'suffix_person_{m2}'] if v not in ('','null',None)}
                morph_spn = gm and (
                    bool(sp1) ^ bool(sp2)
                    or (sp1 and sp2 and sp1 != sp2)
                )

                # non-morphological: identical once you strip a final pronoun ending
                # (use non-sofit equivalents because t1/t2 have already been mapped)
                suffixes = ('נ','מ','נכ','מכ','ון','ה','ו','כ','י')

                def strip_final(w):
                    """Return (stem, suffix) if w ends in one of our pronoun markers, else (w,'')."""
                    for s in suffixes:
                        if w.endswith(s):
                            return w[:-len(s)], s
                    return w, ''

                # Apply the initial-prefix normalization.
                strip_initial = lambda w: w[1:] if isinstance(w, str) and w and w[0] in {'ה','ב','ל','מ','כ','ו'} else w

                # Normalize the word cores.
                core1 = norm_mid(strip_initial(t1))
                core2 = norm_mid(strip_initial(t2))

                stem1, suff1 = strip_final(core1)
                stem2, suff2 = strip_final(core2)

                no_morph_spn = (
                    not gm
                    and stem1 == stem2
                    and (bool(suff1) ^ bool(suff2))
                )

                # final assignment
                df.loc[idxs, 'Suffixed Pronoun'] = morph_spn or no_morph_spn
                df.loc[
                    idxs,
                    'certainty_Suffixed Pronoun'
                ] = 1 if morph_spn else (0 if no_morph_spn else '')


                # —— GRAMMATICAL (refined, no stray iterables) ——
                def nonnull(s):
                    return {v for v in s if v not in ('', None, 'null')}

                wc1   = nonnull(grp[f'word_class_{m1}'])
                wc2   = nonnull(grp[f'word_class_{m2}'])
                st1   = nonnull(grp[f'state_{m1}'])
                st2   = nonnull(grp[f'state_{m2}'])
                stem1 = nonnull(grp[f'verb_stem_{m1}'])
                stem2 = nonnull(grp[f'verb_stem_{m2}'])
                ten1  = nonnull(grp[f'verb_tense_{m1}'])
                ten2  = nonnull(grp[f'verb_tense_{m2}'])

                # 1) word_class mismatch
                cond_wc    = (wc1 != wc2)
                # 2) state mismatch only if both non-empty
                cond_state = bool(st1) and bool(st2) and (st1 != st2)
                # 3) verb_stem mismatch only if both non-empty
                cond_stem  = bool(stem1) and bool(stem2) and (stem1 != stem2)
                # 4) verb_tense mismatch only if both non-empty
                cond_tense = bool(ten1) and bool(ten2) and (ten1 != ten2)

                # Require morphological evidence.
                morph_gram = bool(gm) and (cond_wc or cond_state or cond_stem or cond_tense)

                # now this is a pure bool → safe to broadcast
                df.loc[idxs, 'Grammatical']           = morph_gram
                df.loc[idxs, 'certainty_Grammatical'] = 1 if morph_gram else ''


        # MORPHOLOGICAL non‐morphological subcats → catch any remaining TRUE → certainty 0
        morph_subs = [
            'Determination','Orthographical','Coordination',
            'Preposition','Singular/Plural','Masculine/Feminine',
            'Suffixed Pronoun','Grammatical'
        ]
        nonm_mask = (
            ~strict_mask
            & df[morph_subs].any(axis=1)
        )
        df.loc[nonm_mask, 'MORPHOLOGICAL'] = True
        df.loc[nonm_mask, 'certainty_MORPHOLOGICAL'] = 0
        # LEXICAL Non-morphological: any subcategory TRUE ⇒ LEXICAL with certainty 0
        # Apply after evaluating the lexical subcategories.
        lex_subs = ['Letter Interchange', 'Metathesis', 'Phonetic Affinity', 'Synonym', 'Antonym']
        # if any of those subcats is True (and not already marked by morphology)
        nonm_mask = (
            ~morph_lex_mask
            & df[lex_subs].any(axis=1)
        )
        df.loc[nonm_mask, 'LEXICAL'] = True
        df.loc[nonm_mask, 'certainty_LEXICAL'] = 0


        final_cats = ['UNCLASSIFIABLE','SAME','PLUS/MINUS','INVERSION','MORPHOLOGICAL','LEXICAL'] + morphological_subs + lexical_subs
        for cat in final_cats:
            cert_col = f'certainty_{cat}'
            # 1) any TRUE flag missing a cert? give it 0
            mask_missing = (df[cat] == True) & (df[cert_col] == '')
            df.loc[mask_missing, cert_col] = 0
            # 2) any cert where the flag is not True? clear it
            mask_clear = (df[cat] != True)
            df.loc[mask_clear, cert_col] = ''

        # — ensure each certainty_xxx appears only on the first TRUE row per (Chapter,Verse,Word) —
        group_cols = [f'Chapter_{m1}', f'Verse_{m1}', 'Word']
        for cat in final_cats:
            cert_col = f'certainty_{cat}'
            # for each word‐group...
            for _, grp in df.groupby(group_cols):
                # find the indices within the group where the category is True
                true_idxs = grp.index[df.loc[grp.index, cat] == True]
                # blank out all but the first
                if len(true_idxs) > 1:
                    df.loc[true_idxs[1:], cert_col] = ''

        # — enforce SAME supremacy: no other variant or subcat may override —
        final_cats = ['PLUS/MINUS','INVERSION','MORPHOLOGICAL','LEXICAL'] \
                     + morphological_subs + lexical_subs
        df.loc[df['SAME'], final_cats] = False
        df.loc[df['SAME'], [f'certainty_{c}' for c in final_cats]] = ''


        # ——————————————————————————————————————————————————————————————
        # Enforce UNCLASSIFIABLE supremacy: clear everything else once UNCLASSIFIABLE is True
        other_cats = ['SAME','PLUS/MINUS','INVERSION','MORPHOLOGICAL','LEXICAL'] \
                     + morphological_subs + lexical_subs
        for cat in other_cats:
            df.loc[df['UNCLASSIFIABLE'], cat] = False
            df.loc[df['UNCLASSIFIABLE'], f'certainty_{cat}'] = ''
        # ——————————————————————————————————————————————————————————————

        # Semantic rules are deliberately last: the aggregate Lexical flag and
        # all earlier lexical subcategories must already be final.
        df = apply_bereshit_rules(df, self.df, m1, m2, self.recon,
                                 enabled=self.use_bereshit)
        return df
# —— Preserve integrated BEReshiT labels through the original export cleanup ——
def capture_semantic_predictions(df, m1):
    """Capture each positive BEReshiT decision at alignment-column level.

    The classifier attaches semantic labels to the first lexical morphology
    row, which is not necessarily the first row displayed in the Excel/CSV.
    Retain the parent Lexical certainty exactly as assigned by the classifier.
    """
    group_cols = [f'Chapter_{m1}', f'Verse_{m1}', 'Word']
    predictions = {}
    for key, group in df.groupby(group_cols, sort=False):
        decision = group['bereshit_decision'].iloc[0]
        if decision not in ('Synonym', 'Antonym'):
            continue
        positive = group.loc[true_flag(group[decision])]
        lexical = group.loc[true_flag(group['LEXICAL'])]
        if len(positive) != 1 or lexical.empty:
            raise ValueError(f'Inconsistent BEReshiT classification at {key}')
        certainty = lexical['certainty_LEXICAL']
        certainty = certainty[certainty.notna() & certainty.ne('')]
        if certainty.empty:
            raise ValueError(f'Missing Lexical certainty at {key}')
        predictions[key] = (decision, certainty.iloc[0])
    return predictions


def restore_semantic_predictions(df, m1, predictions):
    """Write semantic predictions once, on the first surviving export row."""
    if not predictions:
        return df
    group_cols = [f'Chapter_{m1}', f'Verse_{m1}', 'Word']
    seen = set()
    for key, group in df.groupby(group_cols, sort=False):
        if key not in predictions:
            continue
        decision, lexical_certainty = predictions[key]
        first = group.index[0]
        df.at[first, 'LEXICAL'] = True
        df.at[first, 'certainty_LEXICAL'] = lexical_certainty
        df.at[first, decision] = True
        df.at[first, f'certainty_{decision}'] = 0
        seen.add(key)
    if seen != set(predictions):
        raise ValueError('Export cleanup removed a BEReshiT-classified alignment column.')
    return df


class CollationManager:
    """Retrieve, align and classify a pair of witnesses.

    The provider need not use HTTP: any object with get_parallel,
    list_parallels and fetch_morph returning the documented data can be used.
    For already aligned, morphology-enriched data, use VariantClassifier directly.
    """
    def __init__(self, client, reconstructed=True):
        self.client = client
        self.reconstructed = reconstructed

    def process(self, m1, m2, chapter, verses=None, full=False):
        from collatex import Collation, collate
        if m1 == m2:
            raise ValueError("Choose two distinct witnesses.")
        client = self.client
        reconstructed = self.reconstructed
        rows = []
        col = str(chapter)
        # Discover verses using the original stopping convention unless specified.
        if verses is None:
            verses = []
            missing, line = 0, 1
            while missing < 34:
                parallel = client.get_parallel(m1, m2, col, str(line))
                if m1 in parallel and m2 in parallel:
                    verses.append(str(line))
                    missing = 0
                else:
                    missing += 1
                line += 1
        else:
            verses = [str(v) for v in verses]
        # —— process each verse ——
        for vs in verses:
            p = client.get_parallel(m1, m2, col, vs)
            if m1 not in p or m2 not in p:
                raise ValueError(f"No parallel passage for {m1}/{m2} at {col}:{vs}")
            text1 = p.get(m1, '')
            text2 = p.get(m2, '')

            raw_tokens1 = text1.split()
            raw_tokens2 = text2.split()

            clean1, _ = TextProcessor.preprocess(text1, reconstructed)
            clean2, _ = TextProcessor.preprocess(text2, reconstructed)

            toks1 = clean1.split()
            toks2 = clean2.split()

            # Map cleaned tokens back to raw tokens in occurrence order.
            cleaned_raw1 = [TextProcessor.preprocess(r, reconstructed)[0] for r in raw_tokens1]
            idx_map1 = {}
            for idx, cr in enumerate(cleaned_raw1): idx_map1.setdefault(cr, []).append(idx)
            occ_map1 = {}
            cleaned_raw2 = [TextProcessor.preprocess(r, reconstructed)[0] for r in raw_tokens2]
            idx_map2 = {}
            for idx, cr in enumerate(cleaned_raw2): idx_map2.setdefault(cr, []).append(idx)
            occ_map2 = {}

            morph_map1 = build_morph_map_multi(client, toks1, m1, [(col, vs)])
            parallels = client.list_parallels(m1, col, vs)
            chapvers_m2 = [(e['column'], e['line']) for e in parallels if e.get('manuscript') == m2] or [(col, vs)]
            morph_map2 = build_morph_map_multi(client, toks2, m2, chapvers_m2)

            coll = Collation()
            coll.add_plain_witness(m1, clean1)
            coll.add_plain_witness(m2, clean2)
            raw = collate(coll, segmentation=False, output='json')
            raw = json.loads(raw) if isinstance(raw, str) else raw

            token_data = []
            pos = 1
            for row in raw['table']:
                grp = row or []
                for cell in grp:
                    if not cell:
                        token_data.append({'sigil':'null','n':'null','pos':pos})
                    else:
                        for t in cell:
                            token_data.append({'sigil': t.get('_sigil','null'), 'n': t.get('n','null'), 'pos': pos})
                pos += 1
            half = len(token_data) // 2

            first = token_data[:half]
            second = token_data[half:]
            for td in first:
                if td['sigil']=='null': td['sigil']=m1
            for td in second:
                if td['sigil']=='null': td['sigil']=m2

            for i in range(half):
                w1 = first[i]['n']; w2 = second[i]['n']
                count1 = occ_map1.get(w1, 0)
                orig1 = raw_tokens1[idx_map1[w1][count1]] if w1 in idx_map1 and count1 < len(idx_map1[w1]) else 'null'
                occ_map1[w1] = count1 + 1
                count2 = occ_map2.get(w2, 0)
                orig2 = raw_tokens2[idx_map2[w2][count2]] if w2 in idx_map2 and count2 < len(idx_map2[w2]) else 'null'
                occ_map2[w2] = count2 + 1

                insts1 = morph_map1.get(w1, []); insts2 = morph_map2.get(w2, [])
                inst1 = insts1[min(count1, len(insts1)-1)] if insts1 else {'infos':[],'chap':'','ver':''}
                inst2 = insts2[min(count2, len(insts2)-1)] if insts2 else {'infos':[],'chap':'','ver':''}

                infos1, infos2 = inst1['infos'], inst2['infos']
                seen_lemmas = []
                for info in infos1 + infos2:
                    if info['lemma'] not in seen_lemmas:
                        seen_lemmas.append(info['lemma'])

                for lm in seen_lemmas:
                    m1_info = next((x for x in infos1 if x['lemma']==lm), {})
                    m2_info = next((x for x in infos2 if x['lemma']==lm), {})
                    entry = {
                        f'Chapter_{m1}': col, f'Verse_{m1}': vs, 'Word': i+1,
                        f'Chapter_{m2}': inst2['chap'], f'Verse_{m2}': inst2['ver'],
                        m1: w1, m2: w2, f'{m1}_orig': orig1, f'{m2}_orig': orig2
                    }
                    for fld in morph_fields:
                        entry[f'{fld}_{m1}'] = m1_info.get(fld,'null')
                        entry[f'{fld}_{m2}'] = m2_info.get(fld,'null')
                    entry['letter_pair'] = ''
                    rows.append(entry)

        if not rows:
            raise ValueError("No aligned readings with morphology were retrieved.")
        df = pd.DataFrame(rows)
        variant_cols = ['SAME','PLUS/MINUS','INVERSION','MORPHOLOGICAL','LEXICAL']
        if reconstructed: variant_cols.append('UNCLASSIFIABLE')
        dup = df.duplicated([f'Chapter_{m1}', f'Verse_{m1}', 'Word'])
        df.loc[dup, variant_cols] = ''
        # blank subcategories (Determination…Antonym) on duplicate word-addresses
        subcat_cols = morphological_subs + lexical_subs
        cert_subcat_cols = [f'certainty_{sub}' for sub in subcat_cols]
        if 'letter_pair' in df.columns:
            subcat_cols.append('letter_pair')
        df.loc[dup, subcat_cols + cert_subcat_cols] = ''


        # —— merge paired morphology-only rows and drop extra ones ——
        m1_lem = f'lemma_{m1}'
        m2_lem = f'lemma_{m2}'
        to_drop = []

        group_cols = [f'Chapter_{m1}', f'Verse_{m1}', 'Word']
        for _, grp in df.groupby(group_cols):
            idxs = grp.index.tolist()
            # 1) find all rows where only m1 has lemma info
            only_m1 = [
                i for i in idxs
                if df.at[i, m1_lem] != 'null' and df.at[i, m2_lem] == 'null'
            ]
            # 2) find all rows where only m2 has lemma info
            only_m2 = [
                i for i in idxs
                if df.at[i, m1_lem] == 'null' and df.at[i, m2_lem] != 'null'
            ]
            # 3) pair them off in order and merge
            for dst in only_m1:
                if not only_m2:
                    break
                src = only_m2.pop(0)
                # copy all morphology fields from src → dst
                for fld in morph_fields:
                    df.at[dst, f'{fld}_{m2}'] = df.at[src, f'{fld}_{m2}']
                to_drop.append(src)

        # 4) now drop every “extra” src row we merged from
        if to_drop:
            df = df.drop(index=to_drop).reset_index(drop=True)


        classifier = VariantClassifier(df, m1, m2, reconstructed, df[f'{m1}_orig'].tolist(), df[f'{m2}_orig'].tolist())
        df2 = classifier.classify()
        semantic_predictions = capture_semantic_predictions(df2, m1)


        # —— recompute duplicates on the *final* df2, and blank both flags AND certainties ——
        dup2 = df2.duplicated([f'Chapter_{m1}', f'Verse_{m1}', 'Word'])

        # main variant columns + their certainty columns
        main_cert = [f'certainty_{v}' for v in variant_cols]

        # subcategory columns + their certainty columns
        subcats     = morphological_subs + lexical_subs
        subcat_cert = [f'certainty_{s}' for s in subcats]

        # everything we want to clear on duplicates
        all_blank = variant_cols + main_cert + subcats + subcat_cert
        if 'letter_pair' in df2.columns:
            all_blank.append('letter_pair')

        df2.loc[dup2, all_blank] = ''


        df2 = df2.applymap(lambda x: '' if isinstance(x, str) and x.startswith('\t') else x)


        # —— Drop rows where both lemmas are 'null' **and** there is at least one other row
        # with the same (Chapter, Verse, Word) address
        counts = df2.groupby([f'Chapter_{m1}', f'Verse_{m1}', 'Word'])['Word'].transform('size')
        mask_null = (
            (df2[f'lemma_{m1}'] == 'null') &
            (df2[f'lemma_{m2}'] == 'null') &
            (counts > 1)
        )
        # Do not let null-morphology cleanup erase an entire semantic column.
        if semantic_predictions:
            for key, group in df2.groupby(group_cols, sort=False):
                if key in semantic_predictions and mask_null.loc[group.index].all():
                    mask_null.loc[group.index[0]] = False
        df2 = df2.loc[~mask_null].reset_index(drop=True)
        df2 = restore_semantic_predictions(df2, m1, semantic_predictions)


        if not full:
            to_drop = [f'{fld}_{m1}' for fld in morph_fields] + [f'{fld}_{m2}' for fld in morph_fields]
            if 'letter_pair' in df2.columns: to_drop.append('letter_pair')
            df2 = df2.drop(columns=[c for c in to_drop if c in df2.columns])


        # ── Reorder category and subcategory columns for export. ──
        orig_cols = list(df2.columns)

        # 1) build a set of all the columns we’re going to “move”
        move_cols = []
        for v in variant_cols:
            move_cols += [v, f'certainty_{v}']
        for sub in morphological_subs + lexical_subs:
            move_cols += [sub, f'certainty_{sub}']
        if 'letter_pair' in orig_cols:
            move_cols.append('letter_pair')

        # 2) Define the export column order.
        ordered = []
        # the 4 primary variants
        for v in ['SAME', 'PLUS/MINUS', 'INVERSION', 'MORPHOLOGICAL']:
            ordered += [v, f'certainty_{v}']
            if v == 'MORPHOLOGICAL':
                for sub in morphological_subs:
                    ordered += [sub, f'certainty_{sub}']

        # then LEXICAL and its subs
        ordered += ['LEXICAL', 'certainty_LEXICAL']
        for sub in lexical_subs:
            if sub == 'Letter Interchange':
                ordered += [sub, 'letter_pair', f'certainty_{sub}']
            else:
                ordered += [sub, f'certainty_{sub}']

        # Append Unclassifiable when included.
        if 'UNCLASSIFIABLE' in variant_cols:
            ordered += ['UNCLASSIFIABLE', 'certainty_UNCLASSIFIABLE']

        # Append the BEReshiT diagnostic fields (including the scores) at the end.
        move_cols += SEMANTIC_COLUMNS
        ordered += SEMANTIC_COLUMNS

        # 3) rebuild df2 so all the untouched columns stay where they were,
        #    then append our ordered block in that exact order
        df2 = df2[
            [c for c in orig_cols if c not in move_cols]
            + [c for c in ordered if c in orig_cols]
        ]
        return df2


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("witness_1")
    parser.add_argument("witness_2")
    parser.add_argument("--chapter", required=True, help="Column/chapter of the first witness")
    parser.add_argument("--verses", nargs="+", help="Explicit line/verse identifiers (recommended)")
    parser.add_argument("--api-base-url", default=os.environ.get("QUMRAN_API_BASE_URL"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--full", action="store_true", help="Retain morphology columns")
    parser.add_argument("--exclude-reconstructed", action="store_true")
    args = parser.parse_args()
    if not args.api_base_url:
        parser.error("Provide --api-base-url or set QUMRAN_API_BASE_URL.")
    manager = CollationManager(APIClient(args.api_base_url),
                               reconstructed=not args.exclude_reconstructed)
    result = manager.process(args.witness_1, args.witness_2, args.chapter,
                             verses=args.verses, full=args.full)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(result)} rows to {args.output}")


if __name__ == "__main__":
    main()
