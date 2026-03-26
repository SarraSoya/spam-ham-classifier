import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


TOKEN_RE = re.compile(r"[a-z0-9_']+")


# 1) Pretraitement des donnees:
# detection du separateur, chargement des lignes valides, nettoyage du texte,
# tokenisation et creation des n-grammes.
def detect_dialect(sample_text):
    try:
        return csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
    except csv.Error:
        class SimpleDialect(csv.excel):
            delimiter = "\t"
        return SimpleDialect


def load_dataset(path):
    raw_text = Path(path).read_text(encoding="utf-8", errors="ignore")
    dialect = detect_dialect(raw_text[:4096])
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle, dialect)
        for row in reader:
            if not row:
                continue
            if len(row) == 1:
                parts = row[0].split("\t", 1)
                if len(parts) == 2:
                    row = parts
            if len(row) < 2:
                continue
            label = row[0].strip().lower()
            text = row[1].strip()
            if label not in {"spam", "ham"}:
                continue
            if text:
                rows.append((label, text))
    if not rows:
        raise ValueError("No usable rows found in dataset.")
    return rows


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " EMAILTOKEN ", text)
    text = re.sub(r"\d+", " NUMTOKEN ", text)
    tokens = TOKEN_RE.findall(text)
    return [token for token in tokens if len(token) > 1]


def build_ngrams(tokens, ngram_range):
    min_n, max_n = ngram_range
    grams = []
    for n in range(min_n, max_n + 1):
        if n == 1:
            grams.extend(tokens)
            continue
        if len(tokens) < n:
            continue
        for index in range(len(tokens) - n + 1):
            grams.append("_".join(tokens[index:index + n]))
    return grams


def stratified_split(rows, ratios=(0.7, 0.15, 0.15), seed=42):
    groups = defaultdict(list)
    for row in rows:
        groups[row[0]].append(row)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for label_rows in groups.values():
        rng.shuffle(label_rows)
        total = len(label_rows)
        train_end = int(total * ratios[0])
        val_end = train_end + int(total * ratios[1])
        train.extend(label_rows[:train_end])
        val.extend(label_rows[train_end:val_end])
        test.extend(label_rows[val_end:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


# 1) Pretraitement des donnees:
# cette classe transforme les messages en vecteurs numeriques TF-IDF
# ou en simples frequences selon la configuration.
class TfidfVectorizerLite:
    def __init__(self, ngram_range=(1, 1), min_df=1, max_features=None, use_idf=True):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.use_idf = use_idf
        self.vocabulary_ = {}
        self.idf_ = {}

    def fit(self, texts):
        doc_freq = Counter()
        docs = []
        for text in texts:
            grams = build_ngrams(preprocess_text(text), self.ngram_range)
            docs.append(grams)
            doc_freq.update(set(grams))

        items = [(term, freq) for term, freq in doc_freq.items() if freq >= self.min_df]
        items.sort(key=lambda item: (-item[1], item[0]))
        if self.max_features is not None:
            items = items[:self.max_features]

        self.vocabulary_ = {term: idx for idx, (term, _) in enumerate(items)}
        total_docs = max(len(texts), 1)
        self.idf_ = {}
        for term, _ in items:
            freq = doc_freq[term]
            self.idf_[term] = math.log((1 + total_docs) / (1 + freq)) + 1.0
        return self

    def transform(self, texts):
        vectors = []
        for text in texts:
            grams = build_ngrams(preprocess_text(text), self.ngram_range)
            term_counts = Counter(term for term in grams if term in self.vocabulary_)
            if not term_counts:
                vectors.append({})
                continue
            total_terms = sum(term_counts.values())
            vector = {}
            for term, count in term_counts.items():
                tf = count / total_terms
                weight = tf * self.idf_[term] if self.use_idf else float(count)
                vector[self.vocabulary_[term]] = weight
            vectors.append(vector)
        return vectors

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)

    def feature_names(self):
        return [term for term, _ in sorted(self.vocabulary_.items(), key=lambda item: item[1])]


# 2) Entrainement du modele:
# cette classe implemente Multinomial Naive Bayes pour apprendre
# les probabilites des mots dans les classes spam et ham.
class MultinomialNaiveBayesLite:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = []
        self.class_log_prior_ = {}
        self.feature_log_prob_ = {}
        self.class_feature_totals_ = {}
        self.feature_count_ = {}
        self.vocab_size_ = 0

    def fit(self, vectors, labels, vocab_size):
        self.classes_ = sorted(set(labels))
        self.vocab_size_ = vocab_size
        class_counts = Counter(labels)
        feature_counts = {label: defaultdict(float) for label in self.classes_}
        feature_totals = {label: 0.0 for label in self.classes_}

        for vector, label in zip(vectors, labels):
            for idx, value in vector.items():
                feature_counts[label][idx] += value
                feature_totals[label] += value

        total_docs = len(labels)
        self.class_log_prior_ = {
            label: math.log(class_counts[label] / total_docs) for label in self.classes_
        }
        self.feature_count_ = feature_counts
        self.class_feature_totals_ = feature_totals
        self.feature_log_prob_ = {}
        for label in self.classes_:
            denom = feature_totals[label] + self.alpha * vocab_size
            self.feature_log_prob_[label] = {}
            for idx in range(vocab_size):
                numerator = feature_counts[label].get(idx, 0.0) + self.alpha
                self.feature_log_prob_[label][idx] = math.log(numerator / denom)
        return self

    def predict(self, vectors):
        predictions = []
        for vector in vectors:
            best_label = None
            best_score = None
            for label in self.classes_:
                score = self.class_log_prior_[label]
                for idx, value in vector.items():
                    score += value * self.feature_log_prob_[label][idx]
                if best_score is None or score > best_score:
                    best_score = score
                    best_label = label
            predictions.append(best_label)
        return predictions


# 4) Evaluation du modele:
# calcul des metriques principales a partir des vraies etiquettes
# et des predictions du modele.
def evaluate(y_true, y_pred, positive_label="spam"):
    tp = fp = tn = fn = 0
    for truth, pred in zip(y_true, y_pred):
        if truth == positive_label and pred == positive_label:
            tp += 1
        elif truth != positive_label and pred == positive_label:
            fp += 1
        elif truth != positive_label and pred != positive_label:
            tn += 1
        else:
            fn += 1

    total = max(len(y_true), 1)
    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


# 2) Entrainement du modele:
# apprentissage du vectorizer puis du classifieur Naive Bayes.
# 3) Test du modele:
# transformation du jeu d'evaluation et generation des predictions.
# 4) Evaluation du modele:
# mesure des performances obtenues sur le jeu evalue.
def train_and_score(train_rows, eval_rows, config):
    vectorizer = TfidfVectorizerLite(
        ngram_range=config["ngram_range"],
        min_df=config["min_df"],
        max_features=config["max_features"],
        use_idf=config["use_idf"],
    )
    X_train = vectorizer.fit_transform([text for _, text in train_rows])
    y_train = [label for label, _ in train_rows]
    X_eval = vectorizer.transform([text for _, text in eval_rows])
    y_eval = [label for label, _ in eval_rows]

    model = MultinomialNaiveBayesLite(alpha=config["alpha"])
    model.fit(X_train, y_train, vocab_size=len(vectorizer.vocabulary_))
    predictions = model.predict(X_eval)
    metrics = evaluate(y_eval, predictions)
    return model, vectorizer, metrics


def top_terms(model, vectorizer, class_name, limit=15):
    scores = []
    names = vectorizer.feature_names()
    feature_logs = model.feature_log_prob_[class_name]
    for idx, score in feature_logs.items():
        scores.append((names[idx], score))
    scores.sort(key=lambda item: item[1], reverse=True)
    return [term for term, _ in scores[:limit]]


# 5) Tunning et optimisation:
# recherche de la meilleure combinaison d'hyperparametres
# selon le score F1 sur l'ensemble de validation.
def grid_search(train_rows, val_rows):
    configs = []
    for use_idf in (True, False):
        for ngram_range in ((1, 1), (1, 2)):
            for alpha in (0.5, 1.0, 1.5):
                for min_df in (1, 2):
                    for max_features in (500, 1000, 2000, None):
                        configs.append(
                            {
                                "use_idf": use_idf,
                                "ngram_range": ngram_range,
                                "alpha": alpha,
                                "min_df": min_df,
                                "max_features": max_features,
                            }
                        )

    best = None
    for config in configs:
        _, _, metrics = train_and_score(train_rows, val_rows, config)
        score = (metrics["f1"], metrics["precision"], metrics["recall"], metrics["accuracy"])
        if best is None or score > best["score"]:
            best = {"config": config, "metrics": metrics, "score": score}
    return best


def format_pct(value):
    return round(value * 100, 2)


def run_pipeline(dataset_path, output_path):
    # 1) Pretraitement des donnees:
    # chargement du dataset, suppression des doublons
    # et division stratifee en train/validation/test.
    rows = load_dataset(dataset_path)
    unique_rows = list(dict.fromkeys(rows))
    train_rows, val_rows, test_rows = stratified_split(unique_rows, seed=42)

    # 2) Entrainement du modele:
    # premier modele de reference avec TF-IDF + Naive Bayes.
    # 3) Test du modele / 4) Evaluation du modele:
    # calcul des performances de base sur le jeu de test.
    baseline_config = {
        "use_idf": True,
        "ngram_range": (1, 1),
        "alpha": 1.0,
        "min_df": 1,
        "max_features": 1000,
    }
    baseline_model, baseline_vectorizer, baseline_metrics = train_and_score(train_rows, test_rows, baseline_config)

    # 5) Tunning et optimisation:
    # selection des meilleurs hyperparametres sur validation,
    # puis reentrainement sur train + validation.
    best = grid_search(train_rows, val_rows)
    combined_train = train_rows + val_rows
    tuned_model, tuned_vectorizer, tuned_metrics = train_and_score(combined_train, test_rows, best["config"])

    label_counts = Counter(label for label, _ in unique_rows)
    results = {
        "dataset_path": str(Path(dataset_path).resolve()),
        "dataset_size": len(unique_rows),
        "label_distribution": dict(label_counts),
        "split_sizes": {
            "train": len(train_rows),
            "validation": len(val_rows),
            "test": len(test_rows),
        },
        "baseline": {
            "config": baseline_config,
            "metrics": baseline_metrics,
            "top_spam_terms": top_terms(baseline_model, baseline_vectorizer, "spam"),
            "top_ham_terms": top_terms(baseline_model, baseline_vectorizer, "ham"),
        },
        "tuned": {
            "best_validation_config": best["config"],
            "validation_metrics": best["metrics"],
            "test_metrics": tuned_metrics,
            "top_spam_terms": top_terms(tuned_model, tuned_vectorizer, "spam"),
            "top_ham_terms": top_terms(tuned_model, tuned_vectorizer, "ham"),
        },
    }

    Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description="Spam detection with TF-IDF and Naive Bayes in pure Python.")
    parser.add_argument(
        "--dataset",
        default=r"c:\Users\sarra\Downloads\spamhamdata.csv",
        help="Path to the spam/ham dataset.",
    )
    parser.add_argument(
        "--output",
        default="spam_results.json",
        help="Path to the JSON report file.",
    )
    args = parser.parse_args()

    results = run_pipeline(args.dataset, args.output)
    print("Dataset size:", results["dataset_size"])
    print("Label distribution:", results["label_distribution"])
    print("Baseline test metrics:", results["baseline"]["metrics"])
    print("Best validation config:", results["tuned"]["best_validation_config"])
    print("Tuned test metrics:", results["tuned"]["test_metrics"])
    print("Results written to:", Path(args.output).resolve())


if __name__ == "__main__":
    main()
