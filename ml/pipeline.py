"""
ML Pipeline for Interview Answer Scoring
========================================
- 60+ engineered features
- Stacked ensemble (XGBoost, LightGBM, GradientBoosting, RandomForest)
- Confidence calibration
- SHAP explanations

Run: python pipeline.py --train
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter
from dataclasses import dataclass
import re
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.calibration import CalibratedClassifierCV

try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    import lightgbm as lgb
    LGB_OK = True
except ImportError:
    LGB_OK = False

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False

try:
    import spacy
    nlp = spacy.load("en_core_web_lg")
except:
    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        nlp = None

try:
    from sentence_transformers import SentenceTransformer
    SBERT = SentenceTransformer('all-MiniLM-L6-v2')
except:
    SBERT = None

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)


class FeatureExtractor:
    """Extracts 60+ features from interview answers."""
    
    STRONG_VERBS = {"led", "created", "built", "designed", "implemented", "achieved", 
                   "delivered", "launched", "optimized", "transformed", "drove", 
                   "spearheaded", "developed", "architected", "scaled", "reduced", 
                   "increased", "improved", "generated", "saved", "established"}
    
    WEAK_VERBS = {"helped", "assisted", "tried", "attempted", "worked", "participated",
                 "contributed", "supported", "involved", "did", "made", "got", "was"}
    
    FILLERS = {"um", "uh", "like", "you know", "basically", "actually", "literally",
              "honestly", "right", "so", "well", "anyway", "stuff", "things",
              "kind of", "sort of", "i mean", "i guess"}
    
    HEDGING = {"maybe", "might", "could", "possibly", "perhaps", "somewhat",
              "fairly", "quite", "rather", "probably", "think", "believe", "guess"}
    
    STAR_TRIGGERS = {
        "situation": ["when", "while", "during", "at", "context", "background", "working at"],
        "task": ["responsible", "tasked", "goal", "objective", "needed to", "had to", "challenge"],
        "action": ["i implemented", "i created", "i built", "i led", "i designed", "i developed"],
        "result": ["result", "outcome", "achieved", "improved", "increased", "reduced", "saved"]
    }
    
    def __init__(self, use_embeddings: bool = True):
        self.use_embeddings = use_embeddings and SBERT is not None
        self._names = None
    
    @property
    def feature_names(self) -> List[str]:
        if self._names is None:
            self._names = [
                "word_count", "sentence_count", "avg_word_len", "avg_sent_len", "vocab_richness",
                "noun_ratio", "verb_ratio", "adj_ratio", "adv_ratio", "pron_ratio", "propn_ratio",
                "clause_count", "subord_clauses", "sent_complexity", "dep_depth", "tree_depth",
                "star_situation", "star_task", "star_action", "star_result", "star_total", "has_star",
                "strong_verbs", "weak_verbs", "verb_strength", "verb_diversity", "past_tense_ratio",
                "number_count", "pct_count", "money_count", "entity_count", "time_refs", "specificity",
                "filler_count", "filler_ratio", "hedge_count", "first_person", "confidence",
                "flesch", "ttr", "hapax_ratio", "avg_dep_dist", "lexical_density",
                "transitions", "temporal_markers", "paragraph_count",
            ]
            if self.use_embeddings:
                self._names.extend([f"emb_{i}" for i in range(384)])
        return self._names
    
    def extract(self, text: str) -> np.ndarray:
        doc = nlp(text) if nlp else None
        text_lower = text.lower()
        features = []
        
        features.extend(self._basic(text, doc))
        features.extend(self._pos(doc))
        features.extend(self._syntax(doc))
        features.extend(self._star(text_lower, doc))
        features.extend(self._verbs(text_lower, doc))
        features.extend(self._specificity(text, doc))
        features.extend(self._confidence(text_lower))
        features.extend(self._complexity(text, doc))
        features.extend(self._discourse(text_lower))
        
        if self.use_embeddings:
            emb = SBERT.encode(text, convert_to_numpy=True)
            features.extend(emb.tolist())
        
        return np.array(features, dtype=np.float32)
    
    def extract_batch(self, texts: List[str]) -> np.ndarray:
        return np.array([self.extract(t) for t in texts])
    
    def _basic(self, text: str, doc) -> List[float]:
        words = text.split()
        wc = len(words)
        sents = [s.strip() for s in text.split('.') if s.strip()]
        sc = max(len(sents), 1)
        return [
            wc, sc,
            np.mean([len(w) for w in words]) if words else 0,
            wc / sc,
            len(set(w.lower() for w in words)) / max(wc, 1)
        ]
    
    def _pos(self, doc) -> List[float]:
        if not doc:
            return [0.0] * 6
        pos = Counter(t.pos_ for t in doc)
        total = max(len(doc), 1)
        return [pos.get(p, 0) / total for p in ["NOUN", "VERB", "ADJ", "ADV", "PRON", "PROPN"]]
    
    def _syntax(self, doc) -> List[float]:
        if not doc:
            return [0.0] * 5
        clause_deps = {"ccomp", "xcomp", "advcl", "acl", "relcl"}
        clauses = sum(1 for t in doc if t.dep_ in clause_deps)
        sub_markers = {"because", "although", "while", "when", "if", "since"}
        subs = sum(1 for t in doc if t.text.lower() in sub_markers)
        sents = list(doc.sents)
        sc = max(len(sents), 1)
        
        depths = []
        for t in doc:
            d, cur = 0, t
            while cur.head != cur:
                d += 1
                cur = cur.head
            depths.append(d)
        
        return [clauses, subs, clauses / sc, np.mean(depths) if depths else 0, max(depths) if depths else 0]
    
    def _star(self, text_lower: str, doc) -> List[float]:
        scores = {}
        for comp, triggers in self.STAR_TRIGGERS.items():
            scores[comp] = min(sum(1 for t in triggers if t in text_lower), 3)
        
        if doc:
            past = sum(1 for t in doc if t.pos_ == "VERB" and "Past" in str(t.morph))
            if past > 2:
                scores["action"] = min(scores["action"] + 1, 3)
        
        if re.search(r'\d+%|\$[\d,]+|\d+x', text_lower):
            scores["result"] = min(scores["result"] + 1, 3)
        
        total = sum(scores.values())
        complete = 1.0 if all(s >= 1 for s in scores.values()) else 0.0
        return [scores["situation"], scores["task"], scores["action"], scores["result"], total, complete]
    
    def _verbs(self, text_lower: str, doc) -> List[float]:
        if not doc:
            return [0.0] * 5
        verbs = [t.lemma_.lower() for t in doc if t.pos_ == "VERB"]
        total = max(len(verbs), 1)
        strong = sum(1 for v in verbs if v in self.STRONG_VERBS)
        weak = sum(1 for v in verbs if v in self.WEAK_VERBS)
        past = sum(1 for t in doc if t.pos_ == "VERB" and "Past" in str(t.morph))
        return [strong, weak, (strong - weak) / total, len(set(verbs)) / total, past / total]
    
    def _specificity(self, text: str, doc) -> List[float]:
        nums = len(re.findall(r'\b\d+\b', text))
        pcts = len(re.findall(r'\d+%', text))
        money = len(re.findall(r'\$[\d,]+', text))
        ents = len(doc.ents) if doc else 0
        time_refs = sum(1 for e in doc.ents if e.label_ in ["DATE", "TIME"]) if doc else 0
        spec = min((nums + pcts * 2 + money * 2 + ents * 1.5 + time_refs) / 5, 10)
        return [nums, pcts, money, ents, time_refs, spec]
    
    def _confidence(self, text_lower: str) -> List[float]:
        wc = max(len(text_lower.split()), 1)
        fillers = sum(text_lower.count(f) for f in self.FILLERS)
        hedges = sum(text_lower.count(h) for h in self.HEDGING)
        first = sum(text_lower.count(p) for p in ["i ", "i'", "my ", "me "])
        conf = max(-10, min(10, first * 0.5 - hedges * 1.5 - fillers * 2))
        return [fillers, fillers / wc * 100, hedges, first, conf]
    
    def _complexity(self, text: str, doc) -> List[float]:
        words = text.split()
        wc = max(len(words), 1)
        
        syllables = sum(self._syllables(w) for w in words)
        sc = max(len(text.split('.')), 1)
        flesch = max(0, min(100, 206.835 - 1.015 * (wc / sc) - 84.6 * (syllables / wc))) if wc else 50
        
        unique = len(set(w.lower() for w in words))
        ttr = unique / wc
        
        freq = Counter(w.lower() for w in words)
        hapax = sum(1 for w, c in freq.items() if c == 1) / wc
        
        dep_dist = 0
        lex_dens = 0
        if doc:
            dists = [abs(t.i - t.head.i) for t in doc if t.head != t]
            dep_dist = np.mean(dists) if dists else 0
            content = sum(1 for t in doc if t.pos_ in {"NOUN", "VERB", "ADJ", "ADV"})
            lex_dens = content / max(len(doc), 1)
        
        return [flesch, ttr, hapax, dep_dist, lex_dens]
    
    def _discourse(self, text_lower: str) -> List[float]:
        transitions = ["however", "therefore", "furthermore", "additionally", "consequently", 
                      "moreover", "first", "second", "finally", "in conclusion", "as a result"]
        temporal = ["when", "then", "after", "before", "during", "while", "next", "eventually"]
        
        trans_count = sum(text_lower.count(t) for t in transitions)
        temp_count = sum(text_lower.count(t) for t in temporal)
        paras = max(text_lower.count('\n\n') + 1, 1)
        
        return [trans_count, temp_count, paras]
    
    def _syllables(self, word: str) -> int:
        word = word.lower()
        count = 0
        prev = False
        for c in word:
            is_vowel = c in "aeiouy"
            if is_vowel and not prev:
                count += 1
            prev = is_vowel
        if word.endswith("e"):
            count -= 1
        return max(count, 1)


class StackedEnsemble:
    """Stacked ensemble with meta-learner."""
    
    def __init__(self, n_folds: int = 5):
        self.n_folds = n_folds
        self.base_models = {}
        self.meta_model = Ridge(alpha=0.5)
        self.scaler = StandardScaler()
        self.fitted = False
        self._init_models()
    
    def _init_models(self):
        self.base_models = {
            "gb": GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42),
            "rf": RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=-1),
            "ridge": Ridge(alpha=1.0),
        }
        if XGB_OK:
            self.base_models["xgb"] = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, verbosity=0)
        if LGB_OK:
            self.base_models["lgb"] = lgb.LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, verbose=-1)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict:
        print(f"Training stacked ensemble ({len(self.base_models)} models)...")
        
        X_scaled = self.scaler.fit_transform(X)
        n = X_scaled.shape[0]
        oof = np.zeros((n, len(self.base_models)))
        
        y_binned = pd.cut(y, bins=5, labels=False)
        kf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        
        cv_scores = {}
        
        for idx, (name, model) in enumerate(self.base_models.items()):
            fold_scores = []
            
            for train_idx, val_idx in kf.split(X_scaled, y_binned):
                X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
                y_tr, y_val = y[train_idx], y[val_idx]
                
                from sklearn.base import clone
                fold_model = clone(model)
                fold_model.fit(X_tr, y_tr)
                
                preds = fold_model.predict(X_val)
                oof[val_idx, idx] = preds
                fold_scores.append(r2_score(y_val, preds))
            
            cv_scores[name] = np.mean(fold_scores)
            model.fit(X_scaled, y)
            print(f"  {name}: CV R² = {cv_scores[name]:.4f}")
        
        meta_features = np.hstack([oof, X_scaled])
        self.meta_model.fit(meta_features, y)
        
        self.fitted = True
        
        final_preds = self.predict(X)
        ensemble_r2 = r2_score(y, final_preds)
        print(f"  Ensemble R² = {ensemble_r2:.4f}")
        
        return {"cv_scores": cv_scores, "ensemble_r2": ensemble_r2}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        base_preds = np.column_stack([m.predict(X_scaled) for m in self.base_models.values()])
        meta_features = np.hstack([base_preds, X_scaled])
        return np.clip(self.meta_model.predict(meta_features), 1, 10)
    
    def get_importance(self, feature_names: List[str]) -> Dict[str, float]:
        importance = {}
        for name, model in self.base_models.items():
            if hasattr(model, "feature_importances_"):
                for feat, imp in zip(feature_names, model.feature_importances_):
                    importance[feat] = importance.get(feat, 0) + imp
        total = sum(importance.values()) + 1e-10
        return {k: v / total for k, v in sorted(importance.items(), key=lambda x: -x[1])}


class Calibrator:
    """Calibrates confidence scores using isotonic regression."""
    
    def __init__(self):
        self.bins = None
        self.calibrated = None
    
    def fit(self, y_true: np.ndarray, y_pred: np.ndarray):
        from sklearn.isotonic import IsotonicRegression
        self.iso = IsotonicRegression(out_of_bounds='clip')
        self.iso.fit(y_pred, y_true)
    
    def calibrate(self, y_pred: np.ndarray) -> np.ndarray:
        return self.iso.predict(y_pred)


class Explainer:
    """SHAP-based explanations."""
    
    def __init__(self, model, feature_names: List[str], X_background: np.ndarray):
        self.feature_names = feature_names
        self.explainer = None
        
        if not SHAP_OK:
            return
        
        for name in ["xgb", "lgb", "gb"]:
            if name in model.base_models:
                try:
                    self.explainer = shap.TreeExplainer(model.base_models[name])
                    break
                except:
                    pass
    
    def explain(self, X: np.ndarray) -> Dict:
        if not self.explainer:
            return {"available": False}
        
        X = X.reshape(1, -1) if X.ndim == 1 else X
        values = self.explainer.shap_values(X)
        
        n = min(len(self.feature_names), len(values[0]))
        contribs = list(zip(self.feature_names[:n], values[0][:n]))
        contribs.sort(key=lambda x: abs(x[1]), reverse=True)
        
        return {
            "available": True,
            "positive": [(f, float(v)) for f, v in contribs if v > 0][:5],
            "negative": [(f, float(v)) for f, v in contribs if v < 0][:5],
        }


class InterviewScorer:
    """Complete scoring system."""
    
    def __init__(self):
        self.extractor = FeatureExtractor(use_embeddings=SBERT is not None)
        self.model = StackedEnsemble()
        self.calibrator = Calibrator()
        self.explainer = None
        self.trained = False
        self.metrics = {}
    
    def train(self, train_path: str = None, test_path: str = None):
        train_path = train_path or DATA_DIR / "train.json"
        test_path = test_path or DATA_DIR / "test.json"
        
        print("=" * 60)
        print("TRAINING INTERVIEW SCORER")
        print("=" * 60)
        
        with open(train_path) as f:
            train_data = json.load(f)["examples"]
        
        print(f"\nExtracting features from {len(train_data)} examples...")
        X_train, y_train = [], []
        for ex in train_data:
            if "answer" in ex and "score" in ex:
                X_train.append(self.extractor.extract(ex["answer"]))
                y_train.append(ex["score"])
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        print(f"Feature matrix: {X_train.shape}")
        
        print("\nTraining ensemble...")
        self.model.fit(X_train, y_train)
        
        print("\nCalibrating...")
        y_pred_train = self.model.predict(X_train)
        self.calibrator.fit(y_train, y_pred_train)
        
        if test_path and Path(test_path).exists():
            print("\nEvaluating on test set...")
            with open(test_path) as f:
                test_data = json.load(f)["examples"]
            
            X_test, y_test = [], []
            for ex in test_data:
                if "answer" in ex and "score" in ex:
                    X_test.append(self.extractor.extract(ex["answer"]))
                    y_test.append(ex["score"])
            
            X_test = np.array(X_test)
            y_test = np.array(y_test)
            
            y_pred = self.model.predict(X_test)
            
            self.metrics = {
                "r2": r2_score(y_test, y_pred),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
                "mae": mean_absolute_error(y_test, y_pred),
                "within_1": np.mean(np.abs(y_test - y_pred) <= 1) * 100,
                "within_2": np.mean(np.abs(y_test - y_pred) <= 2) * 100,
            }
            
            print(f"\nTest Results:")
            print(f"  R²:           {self.metrics['r2']:.4f}")
            print(f"  RMSE:         {self.metrics['rmse']:.4f}")
            print(f"  MAE:          {self.metrics['mae']:.4f}")
            print(f"  Within 1 pt:  {self.metrics['within_1']:.1f}%")
            print(f"  Within 2 pts: {self.metrics['within_2']:.1f}%")
        
        non_emb = 46
        self.explainer = Explainer(self.model, self.extractor.feature_names[:non_emb], X_train[:100, :non_emb])
        
        self.trained = True
        self.save()
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
    
    def score(self, answer: str) -> Dict:
        if not self.trained:
            self.load()
        
        features = self.extractor.extract(answer)
        raw_score = self.model.predict(features.reshape(1, -1))[0]
        calibrated = self.calibrator.calibrate(np.array([raw_score]))[0]
        
        explanation = self.explainer.explain(features[:46]) if self.explainer else {}
        feedback = self._feedback(features, calibrated)
        
        return {
            "score": round(float(calibrated), 1),
            "raw_score": round(float(raw_score), 1),
            "explanation": explanation,
            "feedback": feedback,
            "metrics": {
                "words": int(features[0]),
                "star": float(features[20]),
                "specificity": float(features[31]),
                "confidence": float(features[37]),
            }
        }
    
    def _feedback(self, f: np.ndarray, score: float) -> Dict:
        fb = {"strengths": [], "improvements": [], "tips": []}
        
        if f[0] < 50:
            fb["improvements"].append("Answer too brief. Aim for 150-250 words.")
        elif f[0] > 350:
            fb["improvements"].append("Answer too long. Be more concise.")
        elif 150 <= f[0] <= 250:
            fb["strengths"].append("Good answer length.")
        
        if f[21]:
            fb["strengths"].append("Great STAR structure.")
        elif f[20] < 4:
            fb["improvements"].append("Add STAR structure: Situation, Task, Action, Result.")
        
        if f[22] > f[23]:
            fb["strengths"].append("Strong action verbs.")
        else:
            fb["tips"].append("Use stronger verbs: led, built, achieved vs helped, tried.")
        
        if f[31] >= 6:
            fb["strengths"].append("Excellent specificity with metrics.")
        elif f[31] < 3:
            fb["improvements"].append("Add specific numbers and metrics.")
        
        if f[33] > 3:
            fb["improvements"].append("Reduce filler words.")
        
        if f[35] > 2:
            fb["tips"].append("Sound more confident. Reduce hedging words.")
        
        return fb
    
    def save(self):
        with open(MODEL_DIR / "scorer.pkl", "wb") as f:
            pickle.dump({
                "model": self.model,
                "calibrator": self.calibrator,
                "metrics": self.metrics,
            }, f)
        print(f"Model saved to {MODEL_DIR}")
    
    def load(self):
        path = MODEL_DIR / "scorer.pkl"
        if path.exists():
            with open(path, "rb") as f:
                data = pickle.load(f)
                self.model = data["model"]
                self.calibrator = data["calibrator"]
                self.metrics = data.get("metrics", {})
            self.trained = True
            print(f"Model loaded from {MODEL_DIR}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--test", type=str, help="Test an answer")
    args = parser.parse_args()
    
    scorer = InterviewScorer()
    
    if args.train:
        scorer.train()
    
    if args.test:
        result = scorer.score(args.test)
        print(f"\nScore: {result['score']}/10")
        print(f"Feedback: {result['feedback']}")
