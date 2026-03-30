## ECG Arrhythmia Classification (MIT-BIH, AAMI classes)

This project implements a deep learning pipeline for **beat-level arrhythmia classification** from ECG signals using the **MIT-BIH Arrhythmia Database**.  
Beats are mapped to the **AAMI EC57** classes (N, S, V, F, Q).

---

### 1. Data source (PhysioNet MIT-BIH Arrhythmia Database)

The ECG data come from the **MIT-BIH Arrhythmia Database** on PhysioNet:  
`https://physionet.org/content/mitdb/1.0.0/`  
([MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/)).

Key properties (from the official description):
- 48 half-hour excerpts of **two-channel** ambulatory ECG recordings
- 47 subjects
- Sampling frequency: **360 samples/second per channel**
- ~110,000 **reference beat annotations**, independently reviewed by cardiologists

---

### 2. What we have implemented so far

#### 2.1. Sanity checks on the downloaded dataset

Before using the signals for modeling, we implemented utilities in `src/ecg_arrhythmia/data/mitbih.py` to **inspect and validate** the downloaded data:

- `list_records(db_path)` reads the official `RECORDS` file and lists all record IDs present in the database.
- `basic_sanity_check(record_name, db_path)` loads a record and its annotations and checks that:
  - there are **no NaN values** in the ECG signal,
  - all annotation sample indices lie **within** the signal length,
  - it summarizes the **annotation symbols** (e.g. counts of `N`, `V`, `A`, `F`, …) for that record.
- `quick_database_overview(db_path, max_records)` runs `basic_sanity_check` on multiple records to get a quick picture of the dataset.


#### 2.2. Beat labeling: from MIT-BIH annotations to AAMI classes

MIT-BIH provides **beat-level annotations** (symbols such as `N`, `L`, `R`, `V`, `A`, `F`, `J`, `S`, `P`, `Q`, etc.) stored in `.atr` files. These symbols follow the MIT-BIH standard and represent different beat types (normal, ventricular ectopic, supraventricular ectopic, paced, fusion, unclassifiable, …).

In `src/ecg_arrhythmia/data/label_mapping.py` we defined a **mapping** from these symbols to the 5 **AAMI EC57** classes:

- `N` – Normal beats (e.g. MIT-BIH `N`, `L`, `R`, `e`, `j`)
- `S` – Supraventricular ectopic beats (e.g. `A`, `a`, `J`, `S`)
- `V` – Ventricular ectopic beats (e.g. `V`, `E`)
- `F` – Fusion beats (e.g. `F`)
- `Q` – Unknown / paced / unclassifiable / other (e.g. `P`, `f`, `Q` and anything not explicitly mapped)

Functions:
- `mitbih_symbol_to_aami(symbol)` maps a single MIT-BIH symbol to one of `{N, S, V, F, Q}`.
- `map_symbols_to_aami(symbols)` converts the full `ann.symbol` array from a record into an array of AAMI labels.

This means that our **output labels \(y\)** for the deep learning model are **AAMI classes**, not the raw MIT-BIH symbols.

#### 2.3. Temporal windowing around each beat (construction of X)

For each annotated beat (each sample index `t_i` in `ann.sample`), we construct an input example by extracting a **fixed-length time window** around that beat from the ECG signal.

We use the record’s own sampling frequency `fs` (read from the `.hea` file via `wfdb.rdrecord`) and define the window in **milliseconds**:

- `pre_ms = 200 ms` – time **before** the beat
- `post_ms = 400 ms` – time **after** the beat

These choices are motivated by typical ECG durations:
- **QRS complex**: ~80–120 ms
- **P wave**: ~80–100 ms
- **T wave**: ~160–200 ms
- **RR interval** at rest: ~600–1000 ms  

These standard ranges are consistent with cardiology references such as the Medscape article on normal ECG intervals (`Normal Electrocardiography (ECG) Intervals` – [Medscape, 2024](https://emedicine.medscape.com/article/2172196-overview?utm_source=chatgpt.com&form=fpf)).

With `fs ≈ 360 Hz` (from MIT-BIH):

- `pre_ms = 200 ms` → `pre_samples ≈ 0.2 * 360 ≈ 72` samples  
- `post_ms = 400 ms` → `post_samples ≈ 0.4 * 360 ≈ 144` samples  
- total window length ≈ **216 samples** (~600 ms)

This window is long enough to include:
- a bit of the baseline and the **P wave** before the beat,
- the entire **QRS complex**,
- the **ST segment** and **T wave** after the beat.

In code (see `src/ecg_arrhythmia/data/dataset.py`):

- `ms_to_samples(ms, fs)` converts milliseconds to samples using the actual `fs` from each record.
- `build_record_beat_dataset(record_name, db_path, pre_ms, post_ms, channel)`:
  - loads the record and its annotations,
  - converts `pre_ms` and `post_ms` to `pre_samples` and `post_samples`,
  - selects one ECG channel (currently **channel 0** as baseline choice),
  - for each beat at sample `t`:
    - extracts `signal[t - pre_samples : t + post_samples]` if it fits fully inside the signal,
    - maps the corresponding annotation symbol to an AAMI class.

This produces, for that record:

- `X`: shape `(n_beats, window_len)` – each row is a **time window** (fixed-length vector of ECG samples) corresponding to a beat,
- `y`: shape `(n_beats,)` – each entry is the **AAMI label** for that beat.

#### 2.4. From single-record datasets to full train/val/test sets

To go from one record to the entire database, we implemented functions that:

- **Concatenate multiple records**:
  - `build_full_dataset(db_path, record_names, pre_ms, post_ms, channel)`  
    builds `X` and `y` by applying `build_record_beat_dataset` to all given records and stacking the results.

- **Split the dataset into train / validation / test** using the common DS1/DS2 convention:
  - DS1: records with numeric id `< 200` (e.g. 108–124) → **training set**
  - DS2: records with numeric id `≥ 200` (e.g. 220–234) → used for **validation + test**
  - `get_ds1_ds2_record_ids(db_path)` finds which record IDs belong to DS1 and DS2.
  - Fixed split policy is stored in `src/ecg_arrhythmia/data/split_policy_mitbih.json` and includes explicit lists:
    - `train_records`
    - `val_records`
    - `test_records`
  - `get_fixed_split_record_ids(db_path, split_config_path=None)` loads and validates the policy.
  - `build_train_val_test_splits(db_path, split_config_path=None, ...)`:
    - loads train/val/test record IDs from the JSON policy,
    - builds datasets with exactly those records,
    - returns `X_train, y_train, X_val, y_val, X_test, y_test`.
  - This makes experiments **fully reproducible and traceable** across runs.

#### 2.5. Dealing with class imbalance (preparation step)

Because AAMI classes are unbalanced (many `N`, fewer `S`, `V`, `F`, `Q`), we added a helper to compute **balanced class weights** from `y_train`:

- `get_class_weights(y_train)` (in `dataset.py`) returns:
  - `classes_ordered`: fixed order of classes (e.g. `['F', 'N', 'Q', 'S', 'V']`),
  - `class_weights`: weight for each class in that order, computed with `sklearn.utils.class_weight.compute_class_weight`.

These weights can later be used in the loss function of the deep learning model to reduce the impact of class imbalance.


