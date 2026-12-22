# supervised_vs_rule-based_classification_of_hebrew_variants

This repository contains key resources associated with the paper "Supervised versus Rule-Based Classification of Ancient Hebrew Textual Variants: A Preliminary Comparison".

## Contents

- [hebrew_variant_classification.py](hebrew_variant_classification.py): object-oriented implementation of the rule-based classification method, including retrieval of parallel passages and morphological analyses, textual preprocessing, collation with CollateX, rules for variant categories and subcategories, and the BEReshiT-based semantic extension for synonymy and antonymy.
- [evaluation_comparison.csv](evaluation_comparison.csv): final evaluation subset of 102 word pairs from witnesses of the Book of Ben Sira, including the manually annotated categories and subcategories, the predictions of the supervised and rule-based systems, and information on the correspondence between the manual and automatic alignments.

## Evaluation data

The CSV contains the convention-extended evaluation subset (102 of the original 405 held-out word pairs), of which 94 were strictly matched. It is encoded in UTF-8 with a byte-order mark to facilitate opening the Hebrew text in Excel.

The principal columns are:

- `gold_word_1`, `gold_word_2`, `gold_category`, `gold_subcategory_1`, `gold_subcategory_2`: manually aligned readings and their annotations.
- `classifier_prediction`: final category predicted by the supervised Random Forest classifier.
- `rule_categories`, `rule_subcategories`: final categories and subcategories predicted by the rule-based system; multiple labels are separated by semicolons. An empty prediction indicates that no category was assigned.
- `classifier_correct`, `rule_exact_correct`, `rule_includes_gold`: binary indicators for supervised correctness, exact rule-based agreement, and inclusion of the gold category among the rule-based predictions, respectively.
- `strict_match`, `match_status`, `api_reference`, `api_aligned_column`, `api_raw_1`, `api_raw_2`, `api_word_1`, `api_word_2`: alignment and reading information retained for traceability. The normalized and raw readings may differ owing to editorial conventions. Empty readings may represent gaps.
- The remaining columns retain the rule certainty indicators, semantic diagnostics and subcategory comparison indicators where available. Rule certainty indicators are heuristic flags, not calibrated probabilities.

| Method / scoring criterion | Correct | Rate |
| --- | ---: | ---: |
| Supervised classifier | 87/102 | 85.29% |
| Rule-based classifier: exact category match | 64/102 | 62.75% |
| Rule-based classifier: gold category included | 70/102 | 68.63% |

These results refer to the same 102-pair subset, not the complete supervised test set. Exact agreement requires the predicted category set to equal the gold category; inclusion also accepts additional predicted categories. The CSV preserves the saved final predictions and does not include earlier experimental predictions.

## Rule-based implementation

The present implementation was developed for data from Qumran-Digital and currently requires access to a compatible API for retrieval and morphological analysis. The API address is configurable rather than hard-coded. The model weights, supervised classifier artifact and full training data are not included; the repository provides the core rule-based implementation and the saved comparative evaluation, not a fully self-contained reproduction of the complete experiment.

For the API-based workflow, install the following dependencies (tested with pandas 2.2.3 for the rule-engine smoke test):

```bash
pip install "pandas>=2,<3" numpy requests collatex networkx python-Levenshtein
```

For the semantic component, additionally install PyTorch and Transformers in the same or a separate Python environment. Set the environment variable `BERESHIT_MODEL_DIR` to a local BEReshiT masked-language-model checkpoint directory containing its configuration, weights (`model.safetensors`) and tokenizer files. If these dependencies are in a separate environment, set `BERESHIT_PYTHON` to the corresponding interpreter. The checkpoint may be checked with:

```bash
python hebrew_variant_classification.py --bereshit-check
```

Example invocation (replace the witness identifiers, passage references and API URL with those applicable to the data source):

```bash
python hebrew_variant_classification.py WITNESS_1 WITNESS_2 --chapter 1 --verses 1 2 --api-base-url https://YOUR_API_HOST --output classified_variants.csv --full
```

Alternatively, set `QUMRAN_API_BASE_URL` instead of supplying the URL on the command line. The `--full` option retains morphological details. By default, reconstructed readings are included. Explicit verse identifiers are recommended.

### Adaptation to other data sources

The implemented HTTP adapter uses the following Qumran-Digital endpoints:

| Endpoint | Expected response |
| --- | --- |
| `/parallels/{manuscript}/{column}/{line}` | Mapping of witness identifiers to passage texts |
| `/parallels/list` (tradition, chapter, verse) | Parallel reference records with manuscript, column and line |
| `/lexicometric/{token}` (manuscript, column, line) | Token analyses with occurrence position and morphological-analysis fields |
| `/manuscript/{manuscript}/attributes/column` | Available column identifiers |

The `CollationManager` accepts a substitute data provider implementing the same retrieval methods. Alternatively, `VariantClassifier` can be used directly on a pandas DataFrame of aligned readings with the corresponding morphological fields. The field mapping is documented in the script. Adaptation to resources with distinct editorial conventions or annotation schemes will require further work.

The present code is a consolidation of the core research scripts; the supplied evaluation records were exported separately. The complete comparison has not been rerun with the consolidated script. Further refinement of the rules, followed by a more user-friendly and resource-independent implementation, is planned.
