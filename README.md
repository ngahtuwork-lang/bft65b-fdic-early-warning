# FDIC bank failure early warning

Four chronological validation windows cover filings through 2005Q4. The evaluation applies the locked rule to filings from 2007Q1 through 2025Q2.

**Nguyễn Anh Tú · 11231019 · National Economics University, BFT65B**

Read the [English report](report/FDIC_Supervisory_Backtest.pdf) or open the [executed notebook](outputs/FDIC_Supervisory_Backtest.ipynb). One row is a bank-quarter. The label is failure within the next four quarters. Validation prioritizes distinct banks detected at a quarterly review cap, followed by lead time and pooled average precision.

## Quick start

1. Open the repository root in VS Code and select Python 3.13.5, the version used for the recorded run.
2. Install the pinned packages with `python -m pip install -r requirements.txt`.
3. Run `outputs/fdic_download.ipynb`, or place a complete FDIC snapshot in `data_raw/fdic` with its manifest, quarterly Financials and both dimension tables. For another location set `RAW_DIR` in the main notebook.
4. Run `outputs/FDIC_Supervisory_Backtest.ipynb` from the first cell. The development notebook opens with saved evidence and can rebuild its experiments separately.
5. With Java available, repeat Spark parity after the main notebook using `python src/supervision_spark.py --work work/bft65b_notebook_vi --output work/bft65b_notebook_vi/supervision`. Render the PDF with `python report/render_report.py`.

The main notebook completed in 6 min 24 s from a clean extraction with the full FDIC snapshot and default settings on the Windows reference machine. This excludes installation and API download. A four-quarter fixture restored a missing file and a corrupt file and made zero fetches on the next pass.

After normalizing the data, rerun the matched compute-thread benchmark with `python src/benchmark_threads.py work/bft65b_notebook_vi work/thread_trials.csv`. The published trials retain the OS cache and allow background work. Run the raw-data checks with `python src/quality_cross_checks.py data_raw/fdic work/quality_cross_checks.csv`. The local Spark parity command requires Python and the Java gateway to communicate over loopback. The report's Spark parity numbers come from the recorded reference run.

## Reproduce with VS Code

1. Open the repository folder in VS Code. Use Python 3.13 and select the same Jupyter kernel for both notebooks. Install dependencies with `python -m pip install -r requirements.txt`.
2. Run [the FDIC download notebook](outputs/fdic_download.ipynb). It resumes by quarter. The project snapshot was acquired on 6 November 2026 and covers 1984Q1–2026Q2. Raw Financials are stored under `data_raw/fdic/financials`. Raw data and per-bank predictions remain local. FDIC may revise later downloads.
3. Run [the main notebook](outputs/FDIC_Supervisory_Backtest.ipynb) top to bottom. Set `RAW_DIR` to use an existing matching FDIC snapshot. Development reports stop at 2005Q4 and their outcomes mature by end-2006. Six candidates receive the same four chronological validation windows. The fixed HGB with 40 features is selected in the documented run.
4. The notebook fits the winner on development and writes the operating rule and local model. The score cutoff is chosen on development in a review cost-ratio scenario. Evaluation spans 2007Q1–2025Q2. The scoring cell applies the locked model to each test filing and derives all evaluation tables from those predictions. Choose a separate WORK_DIR for a different input snapshot or model configuration.
5. The Spark SQL execution plans and parity and MLlib records are from the documented local Spark run. With a compatible JVM configured, set RUN_SPARK=True to repeat the MLlib demonstration. To repeat full feature timing measurements, set REMEASURE_FEATURE_BENCHMARK=True. Results depend on CPU, memory, engine versions and OS cache.
6. The report renderer uses the saved notebook figures and accompanying aggregate tables. To regenerate the same report with a public repository link on its first page, run the following from the root after publishing the repository.

```powershell
python report/render_report.py --github-url "https://github.com/ngahtuwork-lang/bft65b-fdic-early-warning"
```

Commit and push the updated PDF before the submission deadline. Keep the repository public until grades are released. On Windows, the renderer uses installed Times New Roman fonts.

## Preserve a filing vintage

After a verified download, run `python src/archive_vintage.py data_raw/fdic work/fdic_vintages`. Each timestamped local capture preserves the bytes of all quarters, both dimensions and the acquisition manifest with SHA-256 digests. Capture again after a refresh to compare revisions. The observation timestamp establishes when this project held these bytes. The first capture cannot establish what was publicly available at earlier filing dates. Keep these archives outside Git.

## Interpretation

At a 3% review cap and a score minimum of 0.1934203, the primary policy flags 9,914 reports, detects 516 of 549 distinct cases and reaches 484 at least 90 days before failure. The USD 10,000 scenario parameter represents a ratio of review cost to the assumed avoidable fraction of resolution loss. It is not an observed price for a false alert. These estimates describe the 2007Q1–2025Q2 filing cohort.

## Reading the operating rule

The 3% quarterly cap represents a staffing scenario. Development selection first counts distinct failed institutions reached at that capacity. A second decision determines which of the shortlisted reports warrant review. The fitted minimum score depends on a scenario for the review cost relative to the avoidable fraction of resolution loss. The evidence table records five development-only scenarios. Reproduce it after running the notebook with `python src/validation_cost_sensitivity.py --work work/bft65b_notebook_vi`. See report pp. 14–18 and Appendix B9 for the assumptions and the observed trade-off.

## Supplementary development checks

The matched forward threshold audit credits either any eligible detection or only warnings at least 90 days before failure. Both dollar rules use the same scenario ratio, the 3% cap and fixed HGB40 rankings. Each score floor is chosen on earlier matured development windows. The early objective removes 604 reviews and 601 false alerts compared with the any-detection objective, with two fewer early cases and the same peak workload. See the development notebook and report Appendix B9. The main notebook shows missed reports and missed banks side by side.

Open the [development validation notebook](outputs/FDIC_Development_Validation_EN.ipynb) to inspect the executed tables and charts. For a rebuild, complete the main notebook’s preparation stage, set `FDIC_NORMALIZED_DIR` if using a custom work directory, then set `REBUILD = True` and use an empty scratch directory. The four folds end in 2005 and outcomes mature by the end of 2006. The supplementary comparisons use the same eligible cases and quarterly review cap. The supplementary comparisons do not change the main review rule.

The P2 audit reconciles development reports from 1,159,480 raw to 1,151,564 eligible on the assumed review date. P3 compares wide and projected lag computation and reports Spark stage counters. P4 checks label maturity, changes validation inputs as a leakage control, and refits HGB40 after removing each economic group. See report pages 9 and 12 and Appendices B3 and B6. In the development notebook, REBUILD repeats the Python audits and RUN_SPARK_PROFILE repeats the Spark stage profile after the extract is available. Java and a local Spark connection are required for that profile. The source scripts read the dated extract created by development_fit.py. The development period ends before the historical test.

Additional sources for these audits are [FFIEC historical data](https://www.ffiec.gov/node/31), [CDR submission flow](https://cdr.ffiec.gov/CDR/Public/CDRHelp/FI%20User%20Guide%20-%20Submission%20flow.htm), [the OCC merger record](https://apps.occ.gov/CAS/home/details?FilingID=g06ryL3poP2N&FilingSubtypeID=1037&FilingTypeID=11), [Costello et al. on restatements](https://doi.org/10.1111/1475-679X.12255), [McSherry et al. on scalability comparisons](https://www.usenix.org/system/files/conference/hotos15/hotos15-paper-mcsherry.pdf), and [Spark stage monitoring](https://spark.apache.org/docs/3.5.8/monitoring.html).

## Sources

**OpenAI Codex** assisted with code revisions, notebook and report editing, PDF generation, and reproducibility checks. These checks included recomputing predictions from the locked model and comparing them with the reported results.

- **[S01]** **NEU BFT65B final assignment and instructor-provided FDIC starter.** The assignment sets the data scope, four-quarter label, time gap and test requirements. Course materials L01 and L02 informed the preprocessing workflow. The acquisition notebook adapts the starter's public API and pagination approach.

- **[S02]** **FDIC BankFind Suite.** The API and dictionary define Financials, Failures and Assistance, Institutions and the field identifiers. The Failures help page defines the estimated resolution-cost measure. The business-combination register provides transaction context for structural exits. [API and field dictionaries](https://api.fdic.gov/banks/docs/) · [Failures data definitions](https://banks.data.fdic.gov/bankfind-suite/failures/help) · [Business combinations](https://banks.data.fdic.gov/bankfind-suite/oscr/business_combinations)

- **[S03]** **FFIEC Central Data Repository.** Individual filing and bulk release follow different schedules. Quarter-end plus 45 days approximates bulk availability. [CDR release timing](https://www.cdr.ffiec.gov/Public/HelpFiles/WelcomeAdditionalInfo.htm)

- **[S04]** **BCBS 239, Little and Rubin, and Wheelock and Wilson.** BCBS 239 motivates accuracy, completeness and traceability. Little and Rubin motivate examining missingness before deleting records. Wheelock and Wilson distinguish failure from acquisition as exit mechanisms. The actual labels and exclusion rules come from the assignment and FDIC fields. [BCBS 239](https://www.bis.org/publ/bcbs239.htm) · [Statistical Analysis with Missing Data](https://doi.org/10.1002/9781119482260) · [Why Do Banks Disappear?](https://fraser.stlouisfed.org/files/docs/publications/frbsl_wp/1995-013.pdf)

- **[S05]** **Correia, Luck and Verner, Failing Banks.** The study motivates capital, earnings, asset quality, growth and funding signals. The notebook tests its own quarterly definitions and lags. [New York Fed Staff Report 1117](https://www.newyorkfed.org/research/staff_reports/sr1117.html)

- **[S06]** **Collier, Forbush, Nuxoll and O’Keefe (2003), and FFIEC.** SCOR uses quarterly accounts for off-site rating surveillance. The UBPR groups capital, earnings and credit-quality ratios. Our prediction target is a four-quarter failure, and Appendix B6 defines the project ratios. [FDIC Banking Review](https://archive.fdic.gov/view/fdic/9808/fdic_9808_DS1.pdf) · [FFIEC UBPR](https://www.ffiec.gov/data/ubpr)

- **[S07]** **Apache Parquet, Polars and Spark SQL.** The sources explain column chunks, row groups, query pushdown and Spark execution. The study times actual queries on the same input and uses key/value agreement for parity. [Parquet specification](https://parquet.apache.org/docs/file-format/) · [Polars lazy optimization](https://docs.pola.rs/user-guide/lazy/optimizations/) · [Armbrust et al., Spark SQL](https://doi.org/10.1145/2723372.2742797) · [Spark Parquet](https://spark.apache.org/docs/3.5.8/sql-data-sources-parquet.html) · [Spark tuning](https://spark.apache.org/docs/3.5.8/sql-performance-tuning.html)

- **[S08]** **Kalibera and Jones, and Mytkowicz et al.** Replication and measurement bias motivate the repeated, matched comparisons and explicit runner conditions. [Rigorous Benchmarking in Reasonable Time](https://kar.kent.ac.uk/33611/45/p63-kaliber.pdf) · [Producing Wrong Data Without Doing Anything Obviously Wrong](https://sape.inf.usi.ch/publications/asplos09.html)

- **[S09]** **James et al., Tibshirani, and Cawley and Talbot.** Classification, regularization and model selection motivate logistic regression, L1 selection and tree ensembles. Model-selection bias motivates comparing candidates on chronological validation folds before fixing the review rule. [An Introduction to Statistical Learning](https://www.statlearning.com/) · [The Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x) · [Model Selection and Selection Bias](https://www.jmlr.org/papers/v11/cawley10a.html)

- **[S10]** **Petropoulos et al. (2020) and Carmona, Climent and Momparler (2019).** The first study compares insolvency classifiers out of time. The second tests boosted trees for US bank failures. Both motivate candidate families. Different cohorts and alarm policies limit comparisons of published performance. [Out-of-time comparison](https://doi.org/10.1016/j.ijforecast.2019.11.005) · [Boosted trees](https://doi.org/10.1016/j.iref.2018.03.008)

- **[S11]** **Saito and Rehmsmeier and scikit-learn.** Precision–recall is informative for rare outcomes. The model uses scikit-learn's AP definition and histogram gradient boosting implementation. [Precision–recall under imbalance](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432) · [Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [Histogram gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) · [Preprocessing and leakage pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

- **[S12]** **Sarlin, the ECB bank distress study, and BLS.** The policy literature motivates weighting missed cases and false alarms. BLS Table 1 reports a May 2024 median hourly wage of USD 43.46 for financial examiners. The assumed review hours, reduction in loss and quarterly workload caps are scenario choices in this project. [On Policymakers' Loss Functions](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1509.pdf) · [Predicting Distress in European Banks](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1597.pdf) · [BLS OEWS wage tables](https://www.bls.gov/news.release/archives/ocwage_04022025.pdf)

- **[S13]** **Correia, Luck and Verner, Supervising Failing Banks.** The study relates actual supervisory actions to resolution costs. It motivates treating risk scores, interventions and losses as different outcomes. [New York Fed Staff Report 1168](https://www.newyorkfed.org/research/staff_reports/sr1168)

- **[S14]** **Code and visual design.** The bankALM example informed the check of event windows. Seaborn and Plotly examples informed figure layouts implemented in Matplotlib. [bankALM backtest](https://github.com/smkwray/bankalm/blob/main/src/bankfragility/validation/failure_backtest.py) · [Seaborn](https://github.com/mwaskom/seaborn) · [Plotly](https://github.com/plotly/plotly.py)

- **[S15]** **Implementation stack.** Requests accesses public data. NumPy, pandas and PyArrow handle tabular computation and I/O. Polars implements the feature pipeline, PySpark supplies parity and MLlib checks, and scikit-learn fits models and computes metrics. Matplotlib renders the figures. Joblib stores fitted objects, psutil measures memory and threadpoolctl controls thread counts. ReportLab generates the PDF. [ReportLab](https://docs.reportlab.com/) Exact versions are pinned in `src/requirements.txt`. [Requests](https://requests.readthedocs.io/) · [NumPy](https://numpy.org/doc/) · [pandas](https://pandas.pydata.org/docs/) · [PyArrow](https://arrow.apache.org/docs/python/) · [Spark MLlib](https://spark.apache.org/docs/3.5.8/ml-guide.html) · [Matplotlib](https://matplotlib.org/stable/) · [Joblib](https://joblib.readthedocs.io/) · [psutil](https://psutil.readthedocs.io/) · [threadpoolctl](https://github.com/joblib/threadpoolctl)

- **[S16] Development diagnostics.** The [reference project](https://github.com/Henryy2510/bank-failure-early-warning) motivated the capital-zero audit, an interpretable distress benchmark and separate reporting of aggregation scale. The [Minneapolis Fed](https://www.minneapolisfed.org/article/2011/measuring-asset-quality) defines the Texas ratio using tangible common equity. Our proxy uses book equity from the extract. The [FFIEC reporting instructions](https://www.fdic.gov/system/files/2024-05/2020-03-051-inserts.pdf) document a later change in capital reporting. A zero alone cannot establish an individual bank’s reporting status.

The development cost analysis also uses the [FDIC OIG review-time interviews](https://www.fdicoig.gov/sites/default/files/reports/2022-08/20-002EVAL.pdf) and [BLS historical CPI-U](https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202412.pdf).

**Hyndman and Athanasopoulos (2021).** The time-series cross-validation chapter motivates assessing each fitted policy on later observations. The four-quarter label maturation rule comes from the project’s failure horizon. [Forecasting: Principles and Practice, 3rd ed.](https://otexts.com/fpp3/tscv.html)

### Research behind the probability diagnostics

- Malikkidou, D., & Strohbach, W. (2025). *Predicting bank distress in Europe: Using machine learning and a novel definition of distress (EBA Staff Paper No. 21)*. European Banking Authority. The study of European bank distress motivates out-of-time assessment and the Brier score. [DOI](https://doi.org/10.2853/8659719).

- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41. Changing event rates motivate the comparison of historical and updated risk levels. The eight-quarter window is a project assumption. [DOI](https://doi.org/10.1162/089976602753284446).

- Van Calster, B., Nieboer, D., Vergouwe, Y., De Cock, B., Pencina, M. J., & Steyerberg, E. W. (2016). A calibration hierarchy for risk models was defined: From utopia to empirical data. *Journal of Clinical Epidemiology, 74*, 167–176. The distinction between average calibration and calibration slope informs the diagnostics for the eligible population and the supervisory shortlist. [DOI](https://doi.org/10.1016/j.jclinepi.2015.12.005).

- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534. Their logistic-regression experiments motivate checking how class-imbalance corrections affect probability estimates. The paired weighted and unweighted HGB results come from this project. [DOI](https://doi.org/10.1093/jamia/ocac093).

### Forward development checks

With the prepared development inputs in `DEV`, run `python src/model_diagnostics.py DEV --predictions DEV/round_scores.parquet` and then `python src/forward_diagnostics.py DEV`. Four windows supply out-of-fold scores. Each of the last three assesses probability calibration and boosting duration chosen on earlier matured windows. The notebooks display grouped reliability, matched review queues and the certificates gained and lost. The sigmoid uses the [scikit-learn calibration framework](https://scikit-learn.org/stable/modules/calibration.html).

After producing the round scores, run `python src/calibration_weight_fit.py DEV` and `python src/calibration_weight_eval.py DEV` for the paired weight and quarterly intercept experiment. See `evidence/calibration_update_protocol.json` for the comparison criteria. The shared queue, native queues and descriptive fixed gate have separate tables in both analysis notebooks.

## First publication with GitHub Desktop

Sign in, choose **File → Add local repository**, select this project folder and click **Publish repository**. Clear **Keep this code private**. The first public push to main can fill the PDF cover automatically using the included GitHub Actions workflow. Wait for its green check, then fetch and pull the updated PDF before submitting. If Actions or repository write permissions are disabled, use the manual render command above and push the resulting PDF. A source ZIP contains the tracked project files. Initialize Git after extracting it if needed.
