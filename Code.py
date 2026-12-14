import pandas as pd
import numpy as np
import pickle
import hashlib
import json
import os
from datetime import datetime, timezone

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score
)

from flask import Flask, request, jsonify
from flask_cors import CORS


# ===================================================
# 1. GENERATE REALISTIC SYNTHETIC FRAUD DATA
# ===================================================

def generate_realistic_data(n=2000, label_noise=0.04):

    # -----------------------------------------------------------
    # NOTE ON REALISM
    # -----------------------------------------------------------
    # An earlier version of this generator gave normal and fraud
    # transactions almost no feature overlap (e.g. amount ~N(2000,800)
    # vs ~N(9000,2500) with every other feature similarly separated).
    # That made the classes trivially separable and the model reported
    # 100% accuracy/precision/recall - a textbook red flag in fraud
    # detection research, not a sign of a good model (see e.g. "Data
    # Leakage and Deceptive Performance: A Critical Examination of
    # Credit Card Fraud Detection Methodologies", arXiv:2506.02703).
    # Real fraud detection is hard precisely because fraudsters mimic
    # normal behavior. The distributions below are brought much closer
    # together, and a small amount of label noise is injected to
    # simulate the fact that historical fraud labels are themselves
    # imperfect - so the model has to work for its accuracy instead
    # of exploiting an unrealistically clean separation.

    np.random.seed(42)

    # -----------------------------
    # NORMAL TRANSACTIONS
    # -----------------------------

    amount_normal = np.random.normal(
        loc=2200,
        scale=1600,
        size=n
    )

    is_night_normal = np.random.binomial(
        1,
        0.28,
        n
    )

    new_device_normal = np.random.binomial(
        1,
        0.18,
        n
    )

    vpn_normal = np.random.binomial(
        1,
        0.12,
        n
    )

    # Cyber-fraud signals (normal users)
    failed_logins_normal = np.random.poisson(
        lam=0.5,
        size=n
    )

    account_age_normal = np.random.normal(
        loc=320,
        scale=260,
        size=n
    )

    ip_risk_normal = np.random.normal(
        loc=18,
        scale=14,
        size=n
    )

    disposable_email_normal = np.random.binomial(
        1,
        0.07,
        n
    )


    # -----------------------------
    # FRAUD TRANSACTIONS
    # -----------------------------

    fraud_count = int(n * 0.18)

    amount_fraud = np.random.normal(
        loc=5200,
        scale=3200,
        size=fraud_count
    )

    is_night_fraud = np.random.binomial(
        1,
        0.55,
        fraud_count
    )

    new_device_fraud = np.random.binomial(
        1,
        0.45,
        fraud_count
    )

    vpn_fraud = np.random.binomial(
        1,
        0.42,
        fraud_count
    )

    # Cyber-fraud signals (fraudulent transactions)
    failed_logins_fraud = np.random.poisson(
        lam=1.6,
        size=fraud_count
    )

    account_age_fraud = np.random.normal(
        loc=140,
        scale=150,
        size=fraud_count
    )

    ip_risk_fraud = np.random.normal(
        loc=48,
        scale=22,
        size=fraud_count
    )

    disposable_email_fraud = np.random.binomial(
        1,
        0.22,
        fraud_count
    )


    # -----------------------------
    # MERGE DATA
    # -----------------------------

    amounts = np.concatenate([
        amount_normal,
        amount_fraud
    ])

    is_night = np.concatenate([
        is_night_normal,
        is_night_fraud
    ])

    new_device = np.concatenate([
        new_device_normal,
        new_device_fraud
    ])

    vpn = np.concatenate([
        vpn_normal,
        vpn_fraud
    ])

    failed_login_attempts = np.concatenate([
        failed_logins_normal,
        failed_logins_fraud
    ])

    account_age_days = np.concatenate([
        account_age_normal,
        account_age_fraud
    ])

    ip_risk_score = np.concatenate([
        ip_risk_normal,
        ip_risk_fraud
    ])

    email_is_disposable = np.concatenate([
        disposable_email_normal,
        disposable_email_fraud
    ])


    # Labels
    is_fraud = np.concatenate([
        np.zeros(n),
        np.ones(fraud_count)
    ])


    # Create DataFrame
    df = pd.DataFrame({

        "amount": amounts,
        "is_night": is_night,
        "new_device": new_device,
        "vpn": vpn,
        "failed_login_attempts": failed_login_attempts,
        "account_age_days": account_age_days,
        "ip_risk_score": ip_risk_score,
        "email_is_disposable": email_is_disposable,
        "is_fraud": is_fraud

    })

    # Make sure transaction amount is not negative
    df["amount"] = df["amount"].clip(lower=100)

    # Clip cyber-fraud signals to realistic ranges
    df["failed_login_attempts"] = df["failed_login_attempts"].clip(lower=0, upper=10)
    df["account_age_days"] = df["account_age_days"].clip(lower=0).round().astype(int)
    df["ip_risk_score"] = df["ip_risk_score"].clip(lower=0, upper=100).round(1)
    df["email_is_disposable"] = df["email_is_disposable"].astype(int)

    # Shuffle rows (they're currently grouped: all normal, then all fraud)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Inject a small amount of label noise to simulate imperfect
    # historical fraud labels, so the classes are not perfectly
    # separable by construction.
    if label_noise > 0:
        rng = np.random.RandomState(42)
        n_flip = int(len(df) * label_noise)
        flip_idx = rng.choice(df.index, size=n_flip, replace=False)
        df.loc[flip_idx, "is_fraud"] = 1 - df.loc[flip_idx, "is_fraud"]

    return df


# ===================================================
# 2. TRAIN FRAUD DETECTION MODEL
# ===================================================

def train_fraud_model():

    print("\n========================================")
    print(" GENERATING FRAUD TRANSACTION DATA")
    print("========================================")

    df = generate_realistic_data()

    print("\nDataset Generated Successfully!")

    # Features
    X = df.drop("is_fraud", axis=1)

    # Target
    y = df["is_fraud"]


    # -----------------------------------------------
    # SPLIT DATA
    # -----------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.25,

        random_state=42,

        stratify=y

    )


    # -----------------------------------------------
    # CREATE RANDOM FOREST MODEL
    # -----------------------------------------------

    print("\n========================================")
    print(" TRAINING RANDOM FOREST MODEL")
    print("========================================")

    model = RandomForestClassifier(

        n_estimators=200,

        random_state=42,

        max_depth=8,

        min_samples_leaf=5

    )


    # -----------------------------------------------
    # STRATIFIED K-FOLD CROSS-VALIDATION
    # -----------------------------------------------
    # A single train/test split can make metrics look artificially
    # clean (or artificially bad) depending on which rows land in the
    # test fold. 5-fold cross-validation reports the mean +/- spread
    # across 5 different splits, which is the honest way to report
    # performance - especially for a fraud model, where accuracy alone
    # is a misleading metric under class imbalance and PR-AUC
    # (average precision) is reported instead/alongside it.

    print("\n========================================")
    print(" 5-FOLD CROSS-VALIDATION (HONEST METRICS)")
    print("========================================")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "average_precision"]
    )

    for metric in ["accuracy", "precision", "recall", "f1", "average_precision"]:
        scores = cv_results[f"test_{metric}"]
        print(f"{metric:>18s}: {scores.mean() * 100:6.2f}%  (+/- {scores.std() * 100:4.2f}%, folds={np.round(scores * 100, 1)})")


    # -----------------------------------------------
    # TRAIN / TEST SPLIT (for confusion matrix + report below)
    # -----------------------------------------------

    # Train Model
    model.fit(X_train, y_train)


    # -----------------------------------------------
    # MAKE PREDICTIONS
    # -----------------------------------------------

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]


    # -----------------------------------------------
    # CALCULATE MODEL METRICS
    # -----------------------------------------------

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    pr_auc = average_precision_score(y_test, y_proba)


    # ===============================================
    # PRINT MODEL PERFORMANCE
    # ===============================================

    print("\n")
    print("========================================")
    print("       FRAUD MODEL PERFORMANCE")
    print("========================================")

    print(f"\nTotal Dataset Size: {len(df)}")

    print(f"Training Samples: {len(X_train)}")

    print(f"Testing Samples: {len(X_test)}")

    print(f"\nFraud Rate: {df['is_fraud'].mean() * 100:.2f}%")


    print("\n----------------------------------------")
    print(" MODEL EVALUATION METRICS")
    print("----------------------------------------")

    print(f"\nAccuracy:  {accuracy * 100:.2f}%")

    print(f"Precision: {precision * 100:.2f}%")

    print(f"Recall:    {recall * 100:.2f}%")

    print(f"F1 Score:  {f1 * 100:.2f}%")

    print(f"PR-AUC:    {pr_auc * 100:.2f}%  (average precision - the metric that matters most under class imbalance)")


    # ===============================================
    # CONFUSION MATRIX
    # ===============================================

    print("\n========================================")
    print(" CONFUSION MATRIX")
    print("========================================")

    cm = confusion_matrix(y_test, y_pred)

    print(cm)

    print("""
Explanation:

[[True Negatives, False Positives],
 [False Negatives, True Positives]]

True Negative  = Normal transaction correctly identified
False Positive = Normal transaction wrongly marked as fraud
False Negative = Fraud transaction missed
True Positive  = Fraud transaction correctly detected
""")


    # ===============================================
    # CLASSIFICATION REPORT
    # ===============================================

    print("========================================")
    print(" CLASSIFICATION REPORT")
    print("========================================")

    print(

        classification_report(

            y_test,

            y_pred,

            target_names=[
                "Normal",
                "Fraud"
            ],

            zero_division=0

        )

    )


    # ===============================================
    # FEATURE IMPORTANCE
    # ===============================================

    print("========================================")
    print(" FEATURE IMPORTANCE")
    print("========================================")

    importance_df = pd.DataFrame({

        "Feature": X.columns,

        "Importance": model.feature_importances_

    })


    importance_df = importance_df.sort_values(

        by="Importance",

        ascending=False

    )


    print(importance_df.to_string(index=False))


    # ===============================================
    # FINAL FIT ON FULL DATASET
    # ===============================================
    # The model above was trained on X_train only, so it could be
    # evaluated on a held-out X_test. For the model that actually gets
    # served by the API, refit on all available data (standard
    # practice once evaluation is done) so no signal is left unused.

    model.fit(X, y)


    # ===============================================
    # SAVE MODEL (+ VERSIONED COPY FOR TRACEABILITY)
    # ===============================================
    # "fraud_model.pkl" is always the model the live API loads (simple,
    # predictable for a hackathon demo). Alongside it, every run is also
    # saved under models/ with a timestamp-based version id, so a given
    # deployed model file can be traced back to a specific training run
    # and its governance-ledger entry (see model_version below).

    model_version = datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")

    os.makedirs("models", exist_ok=True)

    versioned_path = os.path.join("models", f"fraud_model_{model_version}.pkl")

    with open(versioned_path, "wb") as file:

        pickle.dump(model, file)

    with open("fraud_model.pkl", "wb") as file:

        pickle.dump(model, file)


    print("\n========================================")
    print(" MODEL SAVED SUCCESSFULLY")
    print("========================================")

    print(f"\nModel version: {model_version}")

    print(f"Versioned file: {versioned_path}")

    print("Live API file:  fraud_model.pkl")

    print("\n========================================\n")


    # ===============================================
    # MODEL GOVERNANCE LEDGER ENTRY
    # ===============================================
    # Record this training run's provenance (what data it trained on,
    # what it scored, what hyperparameters were used) as a block in a
    # tamper-evident hash chain, separate from the fraud-transaction
    # ledger. This gives a verifiable audit trail of every model that
    # was ever deployed, not just the transactions it later scores.

    global model_ledger_chain

    model_ledger_chain = load_ledger(MODEL_LEDGER_FILE)

    if not model_ledger_chain:
        model_ledger_chain.append(genesis_block("Genesis block - model governance ledger initialized"))
        save_ledger(model_ledger_chain, MODEL_LEDGER_FILE)

    cv_means = {
        metric: round(float(cv_results[f"test_{metric}"].mean()), 4)
        for metric in ["accuracy", "precision", "recall", "f1", "average_precision"]
    }

    append_block(model_ledger_chain, {
        "event": "model_trained",
        "model_version": model_version,
        "model_file": versioned_path,
        "hyperparameters": {
            "n_estimators": model.n_estimators,
            "max_depth": model.max_depth,
            "min_samples_leaf": model.min_samples_leaf,
            "random_state": 42,
        },
        "dataset_size": len(df),
        "fraud_rate": round(float(df["is_fraud"].mean()), 4),
        "features": list(X.columns),
        "cv_metrics_mean": cv_means,
        "holdout_metrics": {
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "pr_auc": round(float(pr_auc), 4),
        },
        "top_features": importance_df.head(3)["Feature"].tolist(),
    }, path=MODEL_LEDGER_FILE)

    is_valid, problems = verify_chain(model_ledger_chain)

    print("========================================")
    print(" MODEL GOVERNANCE LEDGER")
    print("========================================")
    print(f"Training events logged: {len(model_ledger_chain)}")
    print(f"Chain integrity: {'VALID' if is_valid else 'TAMPERED - ' + '; '.join(problems)}")
    print("========================================\n")


    # ===============================================
    # CAPTURE TRAINING-DATA FEATURE STATISTICS (FOR DRIFT CHECKS)
    # ===============================================
    # Snapshot each feature's mean/std on the training distribution so
    # that later /predict requests can be compared against it. This is
    # a lightweight heuristic (z-score distance), not a statistically
    # rigorous drift test (see note in compute_drift()).

    global feature_stats

    feature_stats = {
        col: {
            "mean": float(X[col].mean()),
            "std": float(X[col].std()) or 1e-6,  # avoid div-by-zero for constant columns
        }
        for col in X.columns
    }

    print("========================================")
    print(" TRAINING FEATURE STATISTICS CAPTURED (for drift checks)")
    print("========================================")
    for col, stats in feature_stats.items():
        print(f"{col:>22s}: mean={stats['mean']:.2f}  std={stats['std']:.2f}")
    print("========================================\n")


    return model


# ===================================================
# 2b. EXPLAINABILITY: FLAGGED SIGNALS & RECOMMENDED ACTION
# ===================================================
#
# The model returns a probability, but an analyst (or the customer)
# needs to know *why*. This mirrors the "ingest -> score -> explain -> act"
# pattern used in real-time anti-fraud / cybersecurity threat-response
# systems: once a risk score is produced, the specific contributing
# signals are surfaced in plain language, and a concrete next action
# (approve / step-up verification / block) is attached to it.

def flag_signals(amount, is_night, new_device, vpn, failed_login_attempts,
                  account_age_days, ip_risk_score, email_is_disposable):

    signals = []

    if amount >= 40000:
        signals.append("Elevated transaction amount")

    if is_night:
        signals.append("Night-time activity")

    if new_device:
        signals.append("Unrecognized device")

    if vpn:
        signals.append("VPN / network masking detected")

    if failed_login_attempts >= 3:
        signals.append("Multiple recent failed login attempts")

    if account_age_days <= 30:
        signals.append("Newly created or recently compromised account")

    if ip_risk_score >= 60:
        signals.append("High-risk IP reputation score")

    if email_is_disposable:
        signals.append("Disposable / throwaway email address")

    return signals


def recommend_action(risk_level):

    return {
        "HIGH": "Block & review",
        "MEDIUM": "Require OTP step-up",
        "LOW": "Approve transaction",
    }[risk_level]


# ===================================================
# 2b2. MODEL DRIFT DETECTION (LIGHTWEIGHT HEURISTIC)
# ===================================================
#
# Closes a gap the README itself flagged under "Not verified yet":
# "we did not test for model drift over time". This is NOT a
# statistically rigorous drift test (no PSI, no KL-divergence,
# no sequential hypothesis testing) - it's a simple z-score distance
# check against the training distribution's mean/std, captured once
# at training time (see feature_stats, set in train_fraud_model()).
# It's deliberately scoped this way: cheap to compute per-request,
# needs no extra dependency, and is honest about being a heuristic
# rather than overclaiming statistical rigor it doesn't have.

feature_stats = {}

# Rolling in-memory log of recent drift checks, for the /drift-summary
# endpoint. Capped length; not persisted (session-local, like the
# Analytics dashboard's history) - a real deployment would want this
# in a time-series store instead.
DRIFT_LOG_MAX = 200
drift_log = []

Z_SCORE_DRIFT_THRESHOLD = 3.0  # >3 std devs from training mean = flagged


def compute_drift(transaction):
    """Compares one incoming transaction's feature values against the
    training distribution's mean/std. Returns which features (if any)
    are more than Z_SCORE_DRIFT_THRESHOLD standard deviations away."""

    if not feature_stats:
        return {"checked": False, "reason": "No training statistics captured yet."}

    drifted_features = []
    max_z = 0.0

    for feature, stats in feature_stats.items():
        value = transaction.get(feature)

        if value is None:
            continue

        z = abs(float(value) - stats["mean"]) / stats["std"]
        max_z = max(max_z, z)

        if z > Z_SCORE_DRIFT_THRESHOLD:
            drifted_features.append({
                "feature": feature,
                "value": value,
                "training_mean": round(stats["mean"], 2),
                "training_std": round(stats["std"], 2),
                "z_score": round(z, 2),
            })

    result = {
        "checked": True,
        "is_drifting": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "max_z_score": round(max_z, 2),
    }

    drift_log.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "is_drifting": result["is_drifting"],
        "max_z_score": result["max_z_score"],
        "drifted_feature_names": [d["feature"] for d in drifted_features],
    })

    if len(drift_log) > DRIFT_LOG_MAX:
        del drift_log[: len(drift_log) - DRIFT_LOG_MAX]

    return result


# ===================================================
# 2c. TAMPER-PROOF FRAUD AUDIT LEDGER (HASH CHAIN)
# ===================================================
#
# Every HIGH-risk flagged transaction is appended to a local
# append-only ledger, blockchain-style: each block stores a SHA-256
# hash of its own contents plus the previous block's hash, so the
# blocks form a chain. If anyone edits a past record (e.g. to quietly
# downgrade a flagged transaction after the fact), that block's
# recomputed hash no longer matches what's stored, and every block
# after it breaks too - so tampering anywhere in the history is
# detectable, not just at the edited row.
#
# This is a genuine blockchain data structure (hash-linked, append-only,
# independently verifiable) implemented locally - it does not use a
# public/distributed network, since the goal here is tamper-evidence
# for an audit trail, not decentralized consensus.

LEDGER_FILE = "fraud_ledger.json"

# A second, independent hash chain that records model *training* events
# (governance/provenance trail) rather than flagged transactions. Same
# tamper-evident mechanism, different subject - inspired by the
# "data-driven AI security governance" pattern (log model metadata/
# lineage so every deployed model's provenance is auditable).
MODEL_LEDGER_FILE = "model_governance_ledger.json"


def _hash_block(index, timestamp, data, previous_hash):
    """SHA-256 hash of a block's contents, used as that block's identity
    and as the link the next block points back to."""
    payload = json.dumps(
        {"index": index, "timestamp": timestamp, "data": data, "previous_hash": previous_hash},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_ledger(path=LEDGER_FILE):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return []


def save_ledger(chain, path=LEDGER_FILE):
    with open(path, "w") as f:
        json.dump(chain, f, indent=2)


def genesis_block(note="Genesis block - ledger initialized"):
    timestamp = datetime.now(timezone.utc).isoformat()
    data = {"note": note}
    return {
        "index": 0,
        "timestamp": timestamp,
        "data": data,
        "previous_hash": "0" * 64,
        "hash": _hash_block(0, timestamp, data, "0" * 64),
    }


def append_block(chain, data, path=LEDGER_FILE):
    previous_block = chain[-1]
    index = previous_block["index"] + 1
    timestamp = datetime.now(timezone.utc).isoformat()
    previous_hash = previous_block["hash"]

    block = {
        "index": index,
        "timestamp": timestamp,
        "data": data,
        "previous_hash": previous_hash,
        "hash": _hash_block(index, timestamp, data, previous_hash),
    }

    chain.append(block)
    save_ledger(chain, path)
    return block


def verify_chain(chain):
    """Walks the chain and recomputes every hash. Returns (is_valid, problems)."""
    problems = []

    if not chain:
        return True, problems

    for i, block in enumerate(chain):
        expected_hash = _hash_block(
            block["index"], block["timestamp"], block["data"], block["previous_hash"]
        )

        if block["hash"] != expected_hash:
            problems.append(
                f"Block {block['index']}: stored hash does not match recomputed hash (data was altered)."
            )

        if i > 0 and block["previous_hash"] != chain[i - 1]["hash"]:
            problems.append(
                f"Block {block['index']}: previous_hash does not match block {chain[i - 1]['index']}'s actual hash (chain link broken)."
            )

    return (len(problems) == 0), problems


# ===================================================
# 3. CREATE FLASK APPLICATION
# ===================================================

app = Flask(__name__)
CORS(app)  # Allow the static frontend (opened via file:// or another origin) to call this API


# Global model variable
model = None

# Global fraud audit ledger (hash chain), loaded/created at startup
ledger_chain = []

# Global model governance ledger (hash chain of training events)
model_ledger_chain = []


# ===================================================
# 4. HEALTH CHECK API
# ===================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({

        "message": "Fraud Detection API is Running",

        "status": "success"

    })


@app.route("/health", methods=["GET"])
def health():

    return jsonify({

        "status": "healthy",

        "model_loaded": model is not None

    })


# ===================================================
# 5. FRAUD PREDICTION API
# ===================================================

@app.route("/predict", methods=["POST"])
def predict_fraud():

    try:

        # Get JSON data
        # silent=True: a missing/invalid JSON body (or wrong Content-Type)
        # returns None here instead of raising, so it's handled by the
        # "No JSON data provided" 400 response below - not a 500. Found
        # via the pytest smoke suite (tests/test_app.py) while adding
        # MLOps tooling, not previously covered by manual curl testing.
        data = request.get_json(silent=True)


        # Check if data exists
        if not data:

            return jsonify({

                "error": "No JSON data provided"

            }), 400


        # Required fields
        required_fields = [

            "amount",

            "is_night",

            "new_device",

            "vpn",

            "failed_login_attempts",

            "account_age_days",

            "ip_risk_score",

            "email_is_disposable"

        ]


        # Check missing fields
        for field in required_fields:

            if field not in data:

                return jsonify({

                    "error": f"Missing required field: {field}"

                }), 400


        # -------------------------------------------
        # GET INPUT VALUES
        # -------------------------------------------

        amount = float(data["amount"])

        is_night = int(data["is_night"])

        new_device = int(data["new_device"])

        vpn = int(data["vpn"])

        failed_login_attempts = int(data["failed_login_attempts"])

        account_age_days = int(data["account_age_days"])

        ip_risk_score = float(data["ip_risk_score"])

        email_is_disposable = int(data["email_is_disposable"])


        # Validate binary values
        if is_night not in [0, 1]:

            return jsonify({

                "error": "is_night must be 0 or 1"

            }), 400


        if new_device not in [0, 1]:

            return jsonify({

                "error": "new_device must be 0 or 1"

            }), 400


        if vpn not in [0, 1]:

            return jsonify({

                "error": "vpn must be 0 or 1"

            }), 400


        if email_is_disposable not in [0, 1]:

            return jsonify({

                "error": "email_is_disposable must be 0 or 1"

            }), 400


        # Validate cyber-fraud signal ranges
        if failed_login_attempts < 0:

            return jsonify({

                "error": "failed_login_attempts must be 0 or greater"

            }), 400


        if account_age_days < 0:

            return jsonify({

                "error": "account_age_days must be 0 or greater"

            }), 400


        if not (0 <= ip_risk_score <= 100):

            return jsonify({

                "error": "ip_risk_score must be between 0 and 100"

            }), 400


        # -------------------------------------------
        # CREATE INPUT DATAFRAME
        # -------------------------------------------

        input_data = pd.DataFrame([{

            "amount": amount,

            "is_night": is_night,

            "new_device": new_device,

            "vpn": vpn,

            "failed_login_attempts": failed_login_attempts,

            "account_age_days": account_age_days,

            "ip_risk_score": ip_risk_score,

            "email_is_disposable": email_is_disposable

        }])


        # -------------------------------------------
        # PREDICTION
        # -------------------------------------------

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]


        # -------------------------------------------
        # FRAUD RISK LEVEL
        # -------------------------------------------

        if probability >= 0.80:

            risk_level = "HIGH"

        elif probability >= 0.50:

            risk_level = "MEDIUM"

        else:

            risk_level = "LOW"


        # -------------------------------------------
        # EXPLAINABILITY
        # -------------------------------------------

        flagged_signals = flag_signals(
            amount, is_night, new_device, vpn,
            failed_login_attempts, account_age_days,
            ip_risk_score, email_is_disposable
        )

        recommended_action = recommend_action(risk_level)


        # -------------------------------------------
        # DRIFT CHECK
        # -------------------------------------------
        # Lightweight heuristic: how far is this request's feature set
        # from the distribution the model was trained on?

        drift_check = compute_drift({
            "amount": amount,
            "is_night": is_night,
            "new_device": new_device,
            "vpn": vpn,
            "failed_login_attempts": failed_login_attempts,
            "account_age_days": account_age_days,
            "ip_risk_score": ip_risk_score,
            "email_is_disposable": email_is_disposable,
        })


        # -------------------------------------------
        # AUDIT LEDGER (HIGH-risk transactions only)
        # -------------------------------------------
        # Append a tamper-evident record so that flagged transactions
        # can't be silently altered or deleted after the fact.

        ledger_block = None

        if risk_level == "HIGH":
            ledger_block = append_block(ledger_chain, {
                "amount": amount,
                "is_night": is_night,
                "new_device": new_device,
                "vpn": vpn,
                "failed_login_attempts": failed_login_attempts,
                "account_age_days": account_age_days,
                "ip_risk_score": ip_risk_score,
                "email_is_disposable": email_is_disposable,
                "fraud_probability": round(float(probability), 4),
                "risk_level": risk_level,
                "flagged_signals": flagged_signals,
            })


        # -------------------------------------------
        # RETURN RESULT
        # -------------------------------------------

        return jsonify({

            "status": "success",

            "transaction": {

                "amount": amount,

                "is_night": is_night,

                "new_device": new_device,

                "vpn": vpn,

                "failed_login_attempts": failed_login_attempts,

                "account_age_days": account_age_days,

                "ip_risk_score": ip_risk_score,

                "email_is_disposable": email_is_disposable

            },

            "fraud_prediction": int(prediction),

            "prediction_result":

                "FRAUD"
                if prediction == 1
                else "NORMAL",

            "fraud_probability":

                round(float(probability), 4),

            "fraud_percentage":

                round(float(probability * 100), 2),

            "risk_level":

                risk_level,

            "flagged_signals":

                flagged_signals,

            "recommended_action":

                recommended_action,

            "ledger_block":

                ledger_block,

            "drift_check":

                drift_check

        })


    except ValueError as error:

        return jsonify({

            "error": str(error)

        }), 400


    except Exception as error:

        return jsonify({

            "error": str(error)

        }), 500


# ===================================================
# 5b. FRAUD AUDIT LEDGER API
# ===================================================

@app.route("/ledger", methods=["GET"])
def get_ledger():

    return jsonify({

        "status": "success",

        "block_count": len(ledger_chain),

        "chain": ledger_chain

    })


@app.route("/ledger/verify", methods=["GET"])
def verify_ledger():

    is_valid, problems = verify_chain(ledger_chain)

    return jsonify({

        "status": "success",

        "valid": is_valid,

        "block_count": len(ledger_chain),

        "problems": problems

    })


# ===================================================
# 5c. MODEL GOVERNANCE LEDGER API
# ===================================================

@app.route("/model-ledger", methods=["GET"])
def get_model_ledger():

    return jsonify({

        "status": "success",

        "block_count": len(model_ledger_chain),

        "chain": model_ledger_chain

    })


@app.route("/model-ledger/verify", methods=["GET"])
def verify_model_ledger():

    is_valid, problems = verify_chain(model_ledger_chain)

    return jsonify({

        "status": "success",

        "valid": is_valid,

        "block_count": len(model_ledger_chain),

        "problems": problems

    })


# ===================================================
# 5d. MODEL DRIFT SUMMARY API
# ===================================================

@app.route("/drift-summary", methods=["GET"])
def drift_summary():

    total = len(drift_log)
    drifting = [entry for entry in drift_log if entry["is_drifting"]]

    feature_counts = {}
    for entry in drifting:
        for name in entry["drifted_feature_names"]:
            feature_counts[name] = feature_counts.get(name, 0) + 1

    most_common_feature = max(feature_counts, key=feature_counts.get) if feature_counts else None

    return jsonify({

        "status": "success",

        "requests_tracked": total,

        "drifting_requests": len(drifting),

        "drift_rate": round(len(drifting) / total, 4) if total else 0,

        "most_drifted_feature": most_common_feature,

        "feature_drift_counts": feature_counts,

        "recent": drift_log[-20:][::-1],

        "note": "Heuristic z-score check against training-set mean/std (not PSI/KL-divergence). See README for scope.",

    })


# ===================================================
# 6. RUN APPLICATION
# ===================================================

# ===================================================
# 7. APPLICATION INITIALIZATION (PIPELINE ENTRYPOINT)
# ===================================================
# Runs the training pipeline and ledger setup unconditionally at
# import time - not only under `if __name__ == "__main__"` - so that
# a production WSGI server (gunicorn) that imports this module gets a
# fully trained model and initialized ledgers too, exactly like
# running `python Code.py` directly does. This is what lets the same
# Code.py serve both a local dev run and the Docker/gunicorn image.

def initialize_app():

    global model, ledger_chain

    print("\n========================================")
    print(" AI FRAUD DETECTION SYSTEM")
    print("========================================")


    # Train model (runs the full data-gen -> train -> evaluate ->
    # save -> log-to-governance-ledger pipeline from train_fraud_model())
    model = train_fraud_model()


    # Load (or initialize) the fraud audit ledger
    ledger_chain = load_ledger()

    if not ledger_chain:
        ledger_chain.append(genesis_block())
        save_ledger(ledger_chain)

    is_valid, problems = verify_chain(ledger_chain)

    print("========================================")
    print(" FRAUD AUDIT LEDGER (HASH CHAIN)")
    print("========================================")
    print(f"Blocks loaded: {len(ledger_chain)}")
    print(f"Chain integrity: {'VALID' if is_valid else 'TAMPERED - ' + '; '.join(problems)}")
    print("========================================\n")


initialize_app()


if __name__ == "__main__":

    # Start Flask's built-in dev server (local development only - the
    # Docker image uses gunicorn instead, see Dockerfile).

    print("Starting Flask API (development server)...")

    print("\nAvailable APIs:")

    print("GET  http://127.0.0.1:5000/")

    print("GET  http://127.0.0.1:5000/health")

    print("POST http://127.0.0.1:5000/predict")

    print("GET  http://127.0.0.1:5000/ledger")

    print("GET  http://127.0.0.1:5000/ledger/verify")

    print("GET  http://127.0.0.1:5000/model-ledger")

    print("GET  http://127.0.0.1:5000/model-ledger/verify")

    print("GET  http://127.0.0.1:5000/drift-summary")

    print("\n========================================\n")


    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False

    )
