# AirlineIQ · Airline sentiment analysis

AirlineIQ extends the original Singapore Airlines study to 10 international airlines. It classifies reviews and sentences, identifies service-specific feedback and explains individual predictions.

**[Original notebook](CS_767_NLP_Project-4.ipynb)** · **[Original PDF](CS%20767%20NLP%20Project.ipynb%20-%20Colab.pdf)** · **[Final evaluation](11_final_model_evaluation.ipynb)** · **[Web app](12_deployment.ipynb)**

The original files are preserved. The upgrade follows notebooks 01–12 in order. Explore the [benchmark tables](reports/final_evaluation/metrics.csv) without running the pipeline. DeBERTa-v3 handles reviews and DistilBERT handles sentences. Sentence results measure agreement with VADER pending human validation.

![Comparison on the original Singapore Airlines dataset](reports/final_evaluation/transfer.png)

## Getting started

The GitHub copy excludes passenger datasets, trained weights and notebook outputs. To run the app from a fresh clone, supply the source files below and regenerate the local artifacts using the numbered notebooks. Full reproduction of the LLM benchmark requires Apple Silicon.

Open this folder in VS Code and select **01_airline_eda.ipynb**. Choose the Anaconda Python 3 kernel and click **Run All**. Tested with Python 3.13.9. For a fresh environment install dependencies with `python -m pip install -r requirements.txt`.

## Local sources

- `data/raw/airlines_reviews.csv` contains 8,100 reviews from 10 airlines.
- `data/raw/singapore_airlines_reviews.csv` is the optional 10,000-review CSV copied from the download ending in -2.csv. The similarly named Numbers archive is kept separately and is never read by the pipeline.

Both datasets remain separate. Three cleaned texts match the original corpus after whitespace and case normalization. Exclude overlapping texts from independent evaluations. Verify source licenses before sharing. The data folder is ignored by Git. Free text may contain identifying details even after dropping the reviewer name.

## Reproduce the results

Run `python clean_reviews.py` for the cleaned CSV, row audit and group summaries. Run the notebook for the full analysis, validation checks and charts in reports/. Re-running replaces generated outputs. The raw inputs stay unchanged.

- `data/processed/airlines_clean.csv` holds 8,098 records. Recommended is 1 for yes and 0 for no. Review IDs refer to one-based source records, excluding the header.
- `data/processed/audit.csv` covers all 8,100 input rows. Filter excluded_repeat for dropped copies. Duplicate_group flags all members including the retained rows. Route_mismatch is empty when the opening could not be checked.
- Reports use deduplicated reviews except the route check, which needs the full source order. The first and last years are partial.

## Findings and limitations

52.9% of retained reviews recommend the airline. Median length is 136 words for negative recommendations and 104 for positive recommendations. Check transformer token lengths before truncating reviews.

Of 2,974 checkable route openings, 2,256 disagree with the recorded route. Matches cluster at several row offsets. Verify the metadata against its source before using routes or service scores as labels. No records were shifted. The sample reflects reviewers and cannot establish airline-wide satisfaction.

## Sentiment labeling

Run 02_sentiment_labeling.ipynb after notebook 01. On a new installation, download the NLTK resources once from the project directory with `python -m nltk.downloader -d data/nltk_data punkt_tab vader_lexicon`. Run `python sentiment_labels.py` to rebuild the CSVs alone.

- data/processed/reviews_labeled.csv uses review_label_rating for the 1–4 negative, 5–6 neutral and 7–10 positive rating proxy.
- data/processed/sentences_labeled.csv records Punkt spans and provisional VADER sentence_label_auto predictions. These are not validated ground truth.
- data/annotated/sentence_review.csv is the editable source of human judgments. See section 5 of the notebook. Keep a local backup as data/ is ignored by Git. Exclude annotation_holdout reviews and all their sentences from model development. The remaining records still need train, validation and test splits.

Running the notebook shows four review excerpts for error analysis. Clear notebook outputs before public distribution if source permissions are unresolved.

## Text preprocessing

Run 03_text_preprocessing.ipynb after notebook 02 or use `python preprocess.py`. The tokenizer loads from the project or local Hugging Face cache first. On another machine the first run may download the pinned bert-base-uncased tokenizer. No model weights are required.

- data/splits contains review and sentence manifests plus six CSVs with IDs, text and labels. Use label_id as the target (negative 0, neutral 1, positive 2). Only text enters the feature pipelines.
- The review split is 70/15/15 by airline and rating-derived label, seed 42. All annotation parents and matches to the legacy corpus are excluded. Sentence exclusions are recorded in sentence_manifest.csv. Keep the same manifests across model comparisons. Use validation for tuning and test only for final evaluation.
- artifacts/preprocessing/{reviews,sentences} contains training-fitted tfidf.joblib and separate sparse TF-IDF and packed BERT NPZ files per split. Row order matches each split CSV. Load the BERT arrays once with dict(np.load(path)) and pass row indices to preprocess.bert_batch for dynamic padding. Tokenizer and limits are saved alongside the task folders.
- reports/preprocessing.csv records vocabulary sizes, empty vectors and truncation. Rebuild downstream models when changing inputs, tokenizer or splits.

Sentence benchmarks against automatic targets measure VADER agreement. Keep the human annotation sample separate for independent assessment.

## Traditional model benchmarks

Run 04_traditional_ml.ipynb after notebook 03 to train eight classifiers, evaluate them and regenerate the figures. Running `python traditional_ml.py` refreshes the models, predictions and CSV metrics only. Both commands replace their outputs.

- reports/traditional_ml contains metrics.csv, class_metrics.csv and the two notebook figures.
- artifacts/traditional_ml contains selected.json, model files and predictions keyed by source IDs. Pair each estimator with the fitted TF-IDF vectorizer for the same task from notebook 03. Only load trusted local joblib files.
- The highest validation macro F1 selected logistic regression for reviews and linear SVM for sentences. The review model identified 17 of 100 middle-rated test reviews. Sentence scores measure agreement with VADER pending human evaluation. Reserve the test sets for reporting.

## BERT fine-tuning

Open 05_bert_finetuning.ipynb after notebooks 03 and 04. Run All uses saved results when available. Set RETRAIN to True or run `python bert_finetuning.py` to replace the two checkpoints, predictions and comparison CSVs. Rerun the notebook for the charts and paired bootstrap intervals. Use a fresh kernel after installing requirements. This Mac uses a project-local .bert_deps directory for a compatible huggingface-hub package.

- Both tasks start from bert-base-uncased at revision 86b5e0934494bd15c9632b12f734a8a67f723594. The first run on another machine may download this checkpoint. Training uses MPS when available, then CUDA or CPU. Cached frozen representations require several GB of host memory.
- The last two encoder blocks, pooler and classifier are trainable. The first ten blocks and embeddings are frozen. Checkpoints in artifacts/bert contain only the trainable weights. Keep the original BERT weights, the preprocessing tokenizer and the task-specific best.pt and config.json files.
- Use `from bert_finetuning import classify` and `classify('sentences', ['The crew was wonderful.'])` for a small batch of new text. Use 'reviews' for whole reviews. Scores are uncalibrated.
- Reports in reports/bert compare all five models on identical validation and test records. Test review labels are rating proxies. Sentence targets come from VADER and require independent human validation.

## Transformer comparison

Open 06_transformer_comparison.ipynb after notebooks 03–05. Run All reuses existing predictions and rebuilds the comparison tables, paired bootstrap intervals and figures. Set RETRAIN to True for new training, or REEVALUATE to True to regenerate predictions from existing weights.

- `python transformer_comparison.py train` trains two independent classifiers per architecture. `python transformer_comparison.py evaluate` loads selected checkpoints for validation and test predictions. Each command accepts `--model DistilBERT` or `--model DeBERTa-v3` to restrict it to one architecture.
- The pinned public checkpoints are distilbert/distilbert-base-uncased and microsoft/deberta-v3-base. The script downloads only model and tokenizer files when missing. Review text stays local. SentencePiece reads the Microsoft vocabulary directly.
- Models use the existing train, validation and test records. Each new job updates the final two blocks plus the classification layers. Frozen outputs are cached in memory. The first batch of each partition checks that the split forward pass matches standard inference.
- In artifacts/transformers, each model and task folder holds a best.pt parameter update and config.json. They require the matching base checkpoint. For raw text use `from transformer_comparison import classify` then `classify('DistilBERT', 'reviews', ['I liked the crew.'])`. Scores are uncalibrated.
- `python compare_predictions.py` verifies the prediction rows and writes metrics, class metrics, histories and paired intervals to reports/transformers. Notebook 06 also plots the results. Comparisons reuse BERT predictions from 05. Timing includes preprocessing and validation during training and may vary across runs.

## Zero-shot and three-shot classification

Open 07_llm_classification.ipynb after notebook 06. Run All uses saved results when available. Set RERUN to True to replace both prompt runs for both tasks. The current inference implementation uses Apple Silicon MLX and the pinned mlx-community/Qwen2.5-3B-Instruct-4bit checkpoint. A first run downloads the public model. Classification is local.

- `python llm_classification.py` runs missing jobs or refreshes changed prompts and test inputs. Use `--force` after changing the inference algorithm. No training is performed.
- `python compare_llm.py` recomputes scores from saved test predictions, verifies the matched examples and writes metrics, class confusion counts, prompt changes and review-level paired bootstrap intervals under reports/llm.
- Prompt settings live in llm_classification.py. Three-shot examples are selected from each training partition. The LLM sees complete text. Encoder predictions come from notebook 06 with their original maximum lengths.
- artifacts/llm contains local predictions, label logits, settings and ID-matched outputs. Logits are uncalibrated. The sentence targets reflect VADER and the review targets reflect star ratings. A change in agreement does not necessarily indicate a change in human-rated sentiment accuracy.

## Human validation

Open 08_human_validation.ipynb and Run All, or start the local app with `python annotation_app.py` from the VS Code terminal. Visit http://127.0.0.1:8765. If started from a notebook, keep the kernel running. Use one server and one browser tab at a time.

- Keys 1–3 save negative, neutral or positive. Key 4 flags mixed or unclear sentences. Key 5 defers an item. Arrow keys navigate the current queue and Undo reverses a choice during a session. A note is saved when a choice is made.
- The app writes data/annotated/sentence_review.csv atomically, snapshots the original before the first edit and rejects stale saves. Download labels periodically for an independent backup. Keep these files private. The review_status column separates mixed and skipped rows while leaving human_label blank for notebook 02 compatibility.
- Run notebook 08 again or use `python human_validation.py` to refresh reports/human_validation. Only explicit three-class judgments are scored. Early metrics are provisional. No model results appear in the labeling app.
- `python holdout_predictions.py` rebuilds the hidden sentence predictions from the local artifacts if necessary. Do not change the models after seeing the human evaluation. `python -m unittest test_human_validation` exercises annotation and scoring against temporary copies.

## Aspect-based sentiment

Run 09_aspect_sentiment.ipynb after notebooks 02 and 03. Edit the first example to inspect a new review. The English phrase patterns cover 16 service categories. Each explicit target and sentence is scored locally with [yangheng/deberta-v3-base-absa-v1.1](https://huggingface.co/yangheng/deberta-v3-base-absa-v1.1) at revision 10c9dff335a44073e1352360c3a7bc54dc58eb01. This is a pretrained aspect classifier. No airline-specific target labels were used for training.

- Run `python aspect_sentiment.py` to regenerate evidence, then `python aspect_reports.py` for summaries. The first inference run downloads the pinned weights and tokenizer when absent. Use `python -m unittest test_aspects` after generating the example.
- data/processed/aspects contains local mention evidence with sentence-relative character offsets, review-level aspect predictions, and a separate blind audit sample. Preserve manual audit edits. If inputs or patterns change, archive the old audit file before generating a new sample.
- reports/aspects contains aggregate review counts, airline and annual breakdowns and notebook charts. A service is counted once per review. Conflicting positive and negative predictions yield mixed. Unmentioned services stay absent.
- The analysis excludes annotation parents and legacy overlaps. Notebook 08 remains independent. Percentages are conditional on a detected mention. Human assessment of extraction and target sentiment is pending.

## Word-level model explanations

Open 10_model_explainability.ipynb in VS Code after notebooks 03–06 and use Run All. Section 4 accepts custom text and either a fixed class or each model's predicted class. Section 6 checks one saved validation example per task without displaying raw validation text. Clear any sensitive custom text and outputs before publishing. Install requirements.txt for SHAP, Captum and the rest of the project. On this Mac the new libraries are isolated in .bert_deps.

- explain_sentiment.py uses SHAP on word-presence masks for all four TF-IDF classifiers. It recomputes features from the retained words for each coalition. Exact enumeration is used for up to ten words and sampled permutation SHAP for longer texts. A removed word can change adjacent bigrams.
- Captum Integrated Gradients explains logits for BERT, DistilBERT and DeBERTa-v3 relative to matched-length mask-token inputs. Positions and special tokens are preserved. Character offsets group subword contributions into whitespace-delimited words. Model parameters are frozen. No training is performed.
- explanation_views.py launches isolated workers and renders signed highlights and heatmaps. Compare color intensity only within a row. Score units vary by classifier. reports/explainability contains plots, raw word scores and reconstruction diagnostics for invented examples plus validation prediction checks.
- Run `python -m unittest test_explanations` for word offset and SHAP checks. The notebook additionally verifies embedding-input equivalence, Integrated Gradients residuals and agreement with saved predictions.

## Final evaluation and model selection

Run 11_final_model_evaluation.ipynb in the project environment after notebooks 01–10. Run All uses cached local results. REBUILD=True reruns external inference, overlap checks and warm latency measurements. To recreate the cache from a terminal, run the following in order.

```sh
python external_benchmark.py all
python overlap_check.py
python inference_timing.py
python final_evaluation.py
python -m unittest test_final_evaluation
```

Use the same Anaconda Python environment as the earlier notebooks. On this Mac the executable is /opt/anaconda3/bin/python3. The full benchmark uses the local MLX and PyTorch models. Outputs under artifacts/external contain private text and predictions. Only aggregate tables and plots are written to reports/final_evaluation.

The validation rule picks DeBERTa-v3 for rating-band classification with logistic regression as the CPU alternative. DistilBERT and linear SVM are provisional sentence choices for agreement with VADER. Independent human validation is pending. The machine-readable choices are in reports/final_evaluation/selection.json. Primary inference requires the pinned base model plus artifacts/transformers/{model}/{task}/best.pt and config.json. CPU inference requires the same task's vectorizer and classifier.

Strict external evaluation covers 9,981 reviews and 9,980 sentences after exact and near-duplicate exclusions. The sentence metric does not measure human accuracy. Aspect coverage is reported separately. External scores are descriptive and were not used for tuning.

## Section 12 • AirlineIQ

Open the project folder in VS Code with the same Anaconda interpreter as Section 11. Choose **Tasks → Run Task → AirlineIQ · Start application** from the command palette, or run this in the project terminal.

```sh
/opt/anaconda3/bin/python3 run_airline.py --open
```

Open [AirlineIQ](http://127.0.0.1:8501) or [FastAPI docs](http://127.0.0.1:8120/docs). Stop both processes with Ctrl+C in the launching terminal. Restart after code or checkpoint changes. With both services running, execute [Notebook 12](12_deployment.ipynb) and run `python check_airline_app.py` to verify the UI.

The five pages cover live reviews and sentences, CSV scoring, airline comparisons, service mentions and model insights. Upload UTF-8 CSV files with a header, up to 20 MB and 5,000 rows. Each row is one input. Scores are uncalibrated and SVM margins can be negative. Long transformer inputs use the training token limits. The export flags truncated inputs and retains skipped rows. Formula-like strings are escaped for spreadsheet use.

This is a local single-user app. It requires the earlier model artifacts, cached base and aspect models, NLTK resources, cleaned reviews, aspect aggregates and Section 11 reports. Dependencies are listed in requirements.txt. The service loads checkpoints on demand and serializes inference to manage memory. Explanation workers run separately and can take longer. Text is held in the current Streamlit session and sent to the local API. The app has no authentication and should stay on loopback.
