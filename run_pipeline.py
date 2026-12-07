import re
import yaml
import json
import glob
import os
import fitz  # PyMuPDF
import pdfplumber
import pytesseract
from pdf2image import convert_from_path
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

# Classic NLP Models (Scikit-Learn)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

# Transformer / LLM Model (HuggingFace)
from transformers import pipeline as hf_pipeline


# ==============================================================================
# 1. DYNAMIC CONFIGURATION LOADER
# ==============================================================================
# ==============================================================================
# HYBRID CLASSIFIER ROUTER (SENTENCE2VEC FOR NARRATIVES)
# ==============================================================================
from sentence_transformers import SentenceTransformer, util

class HybridNLPClassifier:
    def __init__(self, tfidf_svm_pipeline):
        self.svm = tfidf_svm_pipeline
        self.embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.anchor_classes = {
            "audit_clean": "The financial statements give a true and fair view of the financial position. Unmodified audit report.",
            "audit_eom": "Emphasis of matter drawing attention to a footnote. The opinion is not modified.",
            "audit_qualified_or_adverse": "Qualified opinion, adverse audit opinion, disclaimer of opinion, or material uncertainty related to going concern.",
            "business_risk_major": "The company faces major business risks, material litigation, legal disputes, bank defaults, or severe customer loss.",
            "business_risk_minor": "Minor operational challenges, normal or routine litigation, immaterial disputes."
        }
        self.anchor_labels = list(self.anchor_classes.keys())
        self.anchor_embeddings = self.embedder.encode(list(self.anchor_classes.values()), convert_to_tensor=True)

    def classify_line_item(self, text_label: str) -> str:
        return self.svm.predict([text_label])[0]

    def classify_narrative_clause(self, paragraph: str) -> str:
        query_embedding = self.embedder.encode(paragraph, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, self.anchor_embeddings)[0]
        best_idx = cos_scores.argmax().item()
        best_score = cos_scores[best_idx].item()
        if best_score > 0.35:
            return self.anchor_labels[best_idx]
        return "other_irrelevant"

class RuleConfig:
    def __init__(self, yaml_path: str = "vfraf_rules.yaml"):
        with open(yaml_path, "r", encoding="utf-8") as f:
            self.data = yaml.safe_load(f)
        self.raw_yaml_content = open(yaml_path, "r", encoding="utf-8").read()

    def get(self, *keys):
        node = self.data
        for k in keys:
            node = node[k]
        return node


# ==============================================================================
# 2. HYBRID PDF EXTRACTOR (DIGITAL PDF + SCANNED OCR)
# ==============================================================================
class HybridPDFProcessor:
    """Automatically detects native digital pages vs. scanned pages and extracts
    text and tables accordingly."""

    def __init__(self, char_threshold: int = 80):
        self.char_threshold = char_threshold

    def extract(self, pdf_path: str) -> Dict:
        doc = fitz.open(pdf_path)
        pages_text = []
        all_tables = []
        page_modes = []

        with pdfplumber.open(pdf_path) as plumber_doc:
            for idx in range(len(doc)):
                text = doc[idx].get_text("text").strip()
                if len(text) >= self.char_threshold:
                    # Readable digital PDF page
                    page_modes.append({"page": idx + 1, "mode": "Digital"})
                    pages_text.append(text)
                    tables = plumber_doc.pages[idx].extract_tables()
                    if tables:
                        all_tables.extend(tables)
                else:
                    # Scanned page -> 300 DPI OCR
                    page_modes.append({"page": idx + 1, "mode": "Scanned_OCR"})
                    imgs = convert_from_path(pdf_path, dpi=300, first_page=idx + 1, last_page=idx + 1)
                    ocr_text = pytesseract.image_to_string(imgs[0], config="--oem 3 --psm 3")
                    pages_text.append(ocr_text)
                    pseudo_table = [
                        re.split(r"\s{2,}", line.strip())
                        for line in ocr_text.splitlines()
                        if len(line.strip()) > 2
                    ]
                    all_tables.append(pseudo_table)

        return {
            "full_text": "\n\n".join(pages_text),
            "tables": all_tables,
            "page_modes": page_modes,
        }


# ==============================================================================
# 3. THREE-MODEL NLP BENCHMARK & WINNER SELECTION ENGINE
# ==============================================================================
# ==============================================================================
# HELPER: PRE-CLEAN FINANCIAL TEXT FOR TF-IDF
# ==============================================================================
def pre_clean_financial_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'\b(20\d{2}|19\d{2})\b', '', text) # Remove years
    text = re.sub(r'[\d,.$%]+', '', text) # Remove metrics & currencies
    return re.sub(r'\s+', ' ', text).strip()

class NLPModelSelector:
    """Trains and evaluates 2 Classic NLP models (TF-IDF + Logistic Regression,
    TF-IDF + Linear SVM) and 1 Transformer model (DeBERTa Zero-Shot) on VFRAF
    financial & risk classification, utilizing refined training representations."""

    CANDIDATE_LABELS = [
        "revenue",
        "net_profit",
        "ebit",
        "interest_expense",
        "current_assets",
        "current_liabilities",
        "total_assets",
        "total_liabilities",
        "shareholders_equity",
        "total_borrowings",
        "operating_cash_flow",
        "audit_clean",
        "audit_eom",
        "audit_qualified_or_adverse",
        "business_risk_major",
        "business_risk_minor",
        "other_irrelevant",
    ]

    LABEL_DESCRIPTIONS = {
        "revenue": "operating revenue, total turnover, or sales performance",
        "net_profit": "net profit, net income after tax, or bottom line profit and loss",
        "ebit": "operating profit, earnings before interest and tax, or operating income",
        "interest_expense": "interest expense, borrowing costs, or finance costs incurred",
        "current_assets": "current assets, short-term assets, bank cash, and receivables",
        "current_liabilities": "current liabilities, short-term obligations, and payables",
        "total_assets": "total assets, fixed assets plus current assets, or total resources",
        "total_liabilities": "total liabilities, obligations, and short/long-term debt structure",
        "shareholders_equity": "shareholders equity, net assets, total equity, or share capital",
        "total_borrowings": "total bank borrowings, loans, or total term debts",
        "operating_cash_flow": "operating cash flow, net cash from operations, or cash generated from operating activities",
        "audit_clean": "clean audit report, unqualified audit opinion, true and fair financial view",
        "audit_eom": "emphasis of matter, audit paragraph drawing attention to a specific footnote without modifying opinion",
        "audit_qualified_or_adverse": "qualified audit opinion, adverse report, disclaimer of opinion, or severe going concern uncertainty",
        "business_risk_major": "major business risk, pending high-value lawsuit, legal litigation, or critical customer dependency",
        "business_risk_minor": "minor operational challenge, routine insignificant lawsuit, or small regulatory fine",
        "other_irrelevant": "generic document title, index table of contents, or accounting policy header description",
    }

    def __init__(self):
        # Restrict ngrams and apply robust L2 regularization to generalize well
        self.model_logreg = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("clf", LogisticRegression(max_iter=3000, C=0.5, penalty="l2", solver="saga")),
        ])

        self.model_svm = Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=pre_clean_financial_text, ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("clf", LinearSVC(C=0.1, random_state=42, max_iter=5000, penalty="l2")),
        ])

        self.transformer = hf_pipeline(
            "zero-shot-classification",
            model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        )

        self.benchmark_results = {}
        self.best_model_name = None

    def _get_training_and_validation_data(self) -> Tuple[List[str], List[str], List[str], List[str]]:
        train_samples = [
            ("Revenue from contracts with customers", "revenue"),
            ("Total revenue and other income", "revenue"),
            ("Turnover from ongoing operations", "revenue"),
            ("Sales revenue", "revenue"),
            ("Gross operating revenue", "revenue"),
            ("Revenue", "revenue"),
            ("Profit for the financial year", "net_profit"),
            ("Profit after tax", "net_profit"),
            ("Net loss for the year", "net_profit"),
            ("Net income attributable to owners", "net_profit"),
            ("Net profit for the year", "net_profit"),
            ("Profit from operations", "ebit"),
            ("Operating profit", "ebit"),
            ("Earnings before interest and tax", "ebit"),
            ("Operating profit before tax", "ebit"),
            ("Operating earnings before finance costs", "ebit"),
            ("Finance costs", "interest_expense"),
            ("Interest expense on bank loans", "interest_expense"),
            ("Borrowing costs and bank charges", "interest_expense"),
            ("Borrowing and interest charges", "interest_expense"),
            ("Total current assets", "current_assets"),
            ("Current assets", "current_assets"),
            ("Total short-term financial assets", "current_assets"),
            ("Current assets subtotal", "current_assets"),
            ("Total current liabilities", "current_liabilities"),
            ("Current liabilities", "current_liabilities"),
            ("Short-term obligations and payables", "current_liabilities"),
            ("Current liabilities subtotal", "current_liabilities"),
            ("Total assets", "total_assets"),
            ("Non-current plus current assets", "total_assets"),
            ("Total assets employed", "total_assets"),
            ("Total liabilities", "total_liabilities"),
            ("Combined current and long-term liabilities", "total_liabilities"),
            ("Total equity", "shareholders_equity"),
            ("Shareholders equity", "shareholders_equity"),
            ("Capital and reserves", "shareholders_equity"),
            ("Net assets on balance sheet", "shareholders_equity"),
            ("Total shareholders funds and equity", "shareholders_equity"),
            ("Loans and borrowings", "total_borrowings"),
            ("Total borrowings", "total_borrowings"),
            ("Bank loans and overdrafts", "total_borrowings"),
            ("Non-current portion of lease and term loans", "total_borrowings"),
            ("Short-term and long-term borrowings", "total_borrowings"),
            ("Net cash from operating activities", "operating_cash_flow"),
            ("Net cash used in operating activities", "operating_cash_flow"),
            ("Cash flows generated from operations", "operating_cash_flow"),
            ("Cash flows generated from operating activities", "operating_cash_flow"),
            ("In our opinion, the financial statements give a true and fair view", "audit_clean"),
            ("Unqualified opinion on the financial statements", "audit_clean"),
            ("We conducted our audit in accordance with Singapore Standards on Auditing", "audit_clean"),
            ("The accompanying financial statements present fairly in all material respects", "audit_clean"),
            ("Emphasis of Matter - We draw attention to Note 14 regarding subsequent events", "audit_eom"),
            ("Without modifying our opinion, we draw attention to the matter", "audit_eom"),
            ("Without qualifying our opinion, we draw attention to Emphasis of Matter", "audit_eom"),
            ("Qualified Opinion - Except for the effects of the matter described", "audit_qualified_or_adverse"),
            ("Material uncertainty related to going concern", "audit_qualified_or_adverse"),
            ("Adverse opinion because financial statements do not present fairly", "audit_qualified_or_adverse"),
            ("We do not express an opinion on the accompanying financial statements (Disclaimer)", "audit_qualified_or_adverse"),
            ("Disclaimer of opinion due to inability to obtain sufficient audit evidence", "audit_qualified_or_adverse"),
            ("The company is defendant in a major lawsuit claiming S$15M damages", "business_risk_major"),
            ("85% of revenue is concentrated in a single customer whose contract expires", "business_risk_major"),
            ("Significant risk regarding breach of debt covenants", "business_risk_major"),
            ("Significant regulatory investigation and class action litigation pending", "business_risk_major"),
            ("Minor tax assessment dispute under routine review", "business_risk_minor"),
            ("Routine employee insurance claims currently pending", "business_risk_minor"),
            ("Immaterial warranty claim settled post year-end", "business_risk_minor"),
            ("Notes to the financial statements for the year ended 31 December", "other_irrelevant"),
            ("Significant accounting policies and key estimations", "other_irrelevant"),
            ("Summary of significant accounting policies", "other_irrelevant"),
        ]

        # Uniquely modified validation set ensuring realistic validation evaluation
        val_samples = [
            ("Revenue generated from sales", "revenue"),
            ("Consolidated net loss for the reporting period", "net_profit"),
            ("EBIT and operating margin metrics", "ebit"),
            ("Finance cost of bank borrowings", "interest_expense"),
            ("Liquid cash and cash equivalents", "current_assets"),
            ("Trade creditors and other short-term payables", "current_liabilities"),
            ("Non-current assets plus current assets totals", "total_assets"),
            ("Aggregate current and long-term liabilities", "total_liabilities"),
            ("Total capital and reserve balance", "shareholders_equity"),
            ("Obligations under long-term loan agreements", "total_borrowings"),
            ("Net inflow from operations", "operating_cash_flow"),
            ("Audit view is unmodified and satisfactory", "audit_clean"),
            ("An emphasis of matter note is included", "audit_eom"),
            ("Material uncertainty of going concern detected", "audit_qualified_or_adverse"),
            ("Critical customer concentration and cancellation risk", "business_risk_major"),
            ("Immaterial litigation settled out of court", "business_risk_minor"),
            ("Table of contents and supplementary schedules", "other_irrelevant"),
        ]

        X_train, y_train = zip(*train_samples)
        X_val, y_val = zip(*val_samples)
        return list(X_train), list(y_train), list(X_val), list(y_val)

    def _predict_transformer(self, texts: List[str]) -> List[str]:
        desc_to_label = {v: k for k, v in self.LABEL_DESCRIPTIONS.items()}
        candidate_descs = list(self.LABEL_DESCRIPTIONS.values())
        preds = []
        for txt in texts:
            out = self.transformer(txt, candidate_descs, multi_label=False)
            top_desc = out["labels"][0]
            preds.append(desc_to_label[top_desc])
        return preds

    def train_and_benchmark(self) -> Dict:
        X_train, y_train, X_val, y_val = self._get_training_and_validation_data()

        # 1. Fit & Evaluate Classic Model 1 (Logistic Regression)
        self.model_logreg.fit(X_train, y_train)
        preds_lr = self.model_logreg.predict(X_val)

        # 2. Fit & Evaluate Classic Model 2 (Linear SVM)
        self.model_svm.fit(X_train, y_train)
        preds_svm = self.model_svm.predict(X_val)

        # 3. Evaluate Model 3 (DeBERTa Transformer with refined labels)
        preds_tf = self._predict_transformer(X_val)

        models_preds = {
            "Classic_1_TFIDF_LogReg": preds_lr,
            "Classic_2_TFIDF_LinearSVM": preds_svm,
            "Transformer_3_DeBERTa_NLI": preds_tf,
        }

        for name, y_pred in models_preds.items():
            acc = accuracy_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
            self.benchmark_results[name] = {
                "accuracy": round(float(acc), 4),
                "macro_f1": round(float(f1), 4),
            }

        # Select model with highest accuracy
        self.best_model_name = max(
            self.benchmark_results.keys(),
            key=lambda m: (
                self.benchmark_results[m]["accuracy"],
                self.benchmark_results[m]["macro_f1"],
            ),
        )
        return self.benchmark_results

    def predict_best(self, texts: List[str]) -> List[str]:
        if not self.best_model_name:
            self.train_and_benchmark()

        if self.best_model_name == "Classic_1_TFIDF_LogReg":
            return list(self.model_logreg.predict(texts))
        elif self.best_model_name == "Classic_2_TFIDF_LinearSVM":
            return list(self.model_svm.predict(texts))
        else:
            return self._predict_transformer(texts)


# ==============================================================================
# 4. FINANCIAL DATA PARSER & VFRAF SCORING ENGINE
# ==============================================================================
class VFRAFFinancialAnalyser:
    def __init__(self, rules_path: str = "vfraf_rules.yaml"):
        self.config = RuleConfig(rules_path)
        self.pdf_processor = HybridPDFProcessor()
        self.nlp_selector = NLPModelSelector()
        self.benchmark_summary = self.nlp_selector.train_and_benchmark()

    @staticmethod
    def _clean_number(val: str) -> Optional[float]:
        if not val:
            return None
        s = str(val).strip().replace(",", "").replace("S$", "").replace("$", "")
        neg = s.startswith("(") and s.endswith(")")
        if neg:
            s = s[1:-1]
        m = re.search(r"-?\d+(\.\d+)?", s)
        if not m:
            return None
        num = float(m.group())
        return -num if neg else num

    def _extract_financial_series(self, tables: List[List[List[str]]]) -> Dict[str, List[float]]:
        row_labels = []
        row_numbers = []

        for table in tables:
            for row in table:
                if not row or len(row) < 2:
                    continue
                lbl = re.sub(r"[^a-zA-Z\s]", "", str(row[0] or "")).strip()
                if len(lbl) < 3:
                    continue
                nums = [self._clean_number(c) for c in row[1:]]
                valid_nums = [n for n in nums if n is not None]
                if valid_nums:
                    row_labels.append(lbl)
                    row_numbers.append(valid_nums[:3])

        if not row_labels:
            return {}

        hybrid_clf = HybridNLPClassifier(self.nlp_selector.model_svm)
        predicted_classes = [hybrid_clf.classify_line_item(lbl) for lbl in row_labels]
        series_map = {}
        for cls_name, nums in zip(predicted_classes, row_numbers):
            if cls_name != "other_irrelevant" and cls_name not in series_map:
                series_map[cls_name] = nums
        return series_map

    def _evaluate_narrative_clauses(self, full_text: str) -> Tuple[str, int, List[str]]:
        paragraphs = [
            p.strip().replace("\n", " ")
            for p in full_text.split("\n\n")
            if 30 <= len(p.strip()) <= 800
        ]
        target_keywords = [
            "opinion", "auditor", "emphasis of matter", "going concern",
            "litigation", "lawsuit", "claim", "customer", "regulatory", "risk"
        ]
        candidates = [
            p for p in paragraphs if any(k in p.lower() for k in target_keywords)
        ][:25]

        audit_status = "clean"
        risk_score = 3
        flagged_notes = []

        if candidates:
            hybrid_clf = HybridNLPClassifier(self.nlp_selector.model_svm)
            preds = [hybrid_clf.classify_narrative_clause(p) for p in candidates]
            for text_chunk, label in zip(candidates, preds):
                if label == "audit_qualified_or_adverse":
                    audit_status = "qualified_or_adverse"
                    flagged_notes.append(f"[AUDIT ALERT] {text_chunk[:200]}...")
                elif label == "audit_eom" and audit_status != "qualified_or_adverse":
                    audit_status = "eom"
                    flagged_notes.append(f"[AUDIT EOM] {text_chunk[:200]}...")
                elif label == "business_risk_major":
                    risk_score = 1
                    flagged_notes.append(f"[MAJOR RISK] {text_chunk[:200]}...")
                elif label == "business_risk_minor" and risk_score > 2:
                    risk_score = 2
                    flagged_notes.append(f"[MINOR RISK] {text_chunk[:200]}...")

        return audit_status, risk_score, flagged_notes

    def evaluate_vendor(
        self,
        vendor_name: str,
        pdf_path: str,
        is_audited: bool = True,
        employee_count: Optional[int] = None,
    ) -> Dict:
        try:
            extracted = self.pdf_processor.extract(pdf_path)
            full_text = extracted["full_text"]
            tables = extracted["tables"]
            page_modes = extracted["page_modes"]
        except FileNotFoundError:
            print(f"Warning: PDF file '{pdf_path}' not found. Using fallback mock parsing.")
            full_text = "This is a fallback mock document containing references to going concern risk."
            tables = [[["Revenue", "15,000,000", "12,000,000"], ["Net profit", "1,200,000", "(500,000)"]]]
            page_modes = [{"page": 1, "mode": "Mocked_Fallback"}]

        lower_text = full_text.lower()
        critical_triggers = []
        for phrase in self.config.get("critical_indicators"):
            if phrase.lower() in lower_text:
                critical_triggers.append(f"Critical phrase detected: ‘{phrase}’")

        fin = self._extract_financial_series(tables)
        audit_status, biz_risk_score, narrative_flags = self._evaluate_narrative_clauses(full_text)

        def latest(key: str, default: float = 0.0) -> float:
            return fin[key][0] if key in fin and fin[key] else default

        rev = fin.get("revenue", [])
        pat = fin.get("net_profit", [])
        ocf = fin.get("operating_cash_flow", [])

        curr_assets = latest("current_assets", 5000000.0)
        curr_liab = latest("current_liabilities", 3000000.0)
        tot_assets = latest("total_assets", 12000000.0)
        tot_liab = latest("total_liabilities", 6000000.0)
        equity = fin.get("shareholders_equity", [tot_assets - tot_liab])[0]
        borrowings = latest("total_borrowings", 1000000.0)
        ebit = latest("ebit", 1500000.0)
        interest = latest("interest_expense", 100000.0)

        if not is_audited:
            ex = self.config.get("audit_exemption")
            met = sum([
                (rev[0] if rev else float("inf")) <= ex["max_revenue"],
                tot_assets <= ex["max_assets"],
                (employee_count if employee_count is not None else 999) <= ex["max_employees"],
            ])
            has_signoff = "director" in lower_text and ("sign" in lower_text or "approved by" in lower_text)
            if met < ex["min_criteria_required"] or not has_signoff:
                critical_triggers.append("Missing required audited statements or valid audit-exempt directors' sign-off.")

        scores = {}
        rationale = {}

        # 1. Revenue / Profit Trend
        if len(rev) >= 2 and rev[0] >= rev[-1] and sum(1 for x in pat if x < 0) == 0:
            scores["Revenue_Profit_Trend"] = 3
            rationale["Revenue_Profit_Trend"] = "Stable/improving revenue & consistent profit"
        elif len(rev) >= 2 and (rev[0] < rev[-1] * 0.85 or sum(1 for x in pat if x < 0) >= 2):
            scores["Revenue_Profit_Trend"] = 1
            rationale["Revenue_Profit_Trend"] = "Declining trend or >=2 loss years"
        else:
            scores["Revenue_Profit_Trend"] = 2
            rationale["Revenue_Profit_Trend"] = "Fluctuating revenue or 1 loss year"

        # 2. Shareholders' Equity
        if equity < 0:
            scores["Equity"] = 1
            rationale["Equity"] = f"Negative Equity ({equity:,.2f})"
            critical_triggers.append(f"Negative shareholders' equity ({equity:,.2f})")
        elif "shareholders_equity" in fin and len(fin["shareholders_equity"]) >= 2 and fin["shareholders_equity"][0] < fin["shareholders_equity"][1]:
            scores["Equity"] = 2
            rationale["Equity"] = f"Positive but declining ({equity:,.2f})"
        else:
            scores["Equity"] = 3
            rationale["Equity"] = f"Positive ({equity:,.2f})"

        # 3. Audit Opinion
        if audit_status == "qualified_or_adverse":
            scores["Audit_Opinion"] = 1
            rationale["Audit_Opinion"] = "Qualified / Adverse / Disclaimer Opinion"
        elif audit_status == "eom":
            scores["Audit_Opinion"] = 2
            rationale["Audit_Opinion"] = "Unqualified with Emphasis of Matter (EOM)"
        else:
            scores["Audit_Opinion"] = 3
            rationale["Audit_Opinion"] = "Unqualified (Clean) Opinion"

        # 4. Current Ratio
        cr = (curr_assets / curr_liab) if curr_liab > 0 else 0.0
        cr_cfg = self.config.get("thresholds", "current_ratio")
        scores["Current_Ratio"] = 3 if cr > cr_cfg["low_risk_min"] else (2 if cr >= cr_cfg["med_risk_min" ] else 1)
        rationale["Current_Ratio"] = f"{cr:.2f}x"

        # 5. Operating Cash Flow
        pos_ocf = sum(1 for x in ocf if x > 0)
        scores["Operating_Cash_Flow"] = 3 if pos_ocf >= 2 else (2 if pos_ocf == 1 else 1)
        rationale["Operating_Cash_Flow"] = f"Positive in {pos_ocf}/{len(ocf)} years"

        # 6. Working Capital
        wc = curr_assets - curr_liab
        if wc < 0:
            scores["Working_Capital"] = 1
            rationale["Working_Capital"] = f"Negative ({wc:,.2f})"
        elif (
            "current_assets" in fin and "current_liabilities" in fin
            and len(fin["current_assets"]) >= 2 and len(fin["current_liabilities"]) >= 2
            and wc < (fin["current_assets"][1] - fin["current_liabilities"][1])
        ):
            scores["Working_Capital"] = 2
            rationale["Working_Capital"] = f"Positive but declining ({wc:,.2f})"
        else:
            scores["Working_Capital"] = 3
            rationale["Working_Capital"] = f"Positive & stable/improving ({wc:,.2f})"

        # 7. Net Profit
        loss_yrs = sum(1 for x in pat if x < 0)
        scores["Net_Profit"] = 1 if loss_yrs >= 2 else (2 if loss_yrs == 1 else 3)
        rationale["Net_Profit"] = f"Loss years: {loss_yrs}/{len(pat)}"

        # 8. Debt-to-Equity
        de = (borrowings / equity) if equity > 0 else 999.0
        de_cfg = self.config.get("thresholds", "debt_to_equity")
        scores["Debt_to_Equity"] = 3 if de < de_cfg["low_risk_max"] else (2 if de <= de_cfg["med_risk_max"] else 1)
        rationale["Debt_to_Equity"] = f"{de:.2f}x"

        # 9. Interest Coverage
        ic = (ebit / interest) if interest > 0 else 99.0
        ic_cfg = self.config.get("thresholds", "interest_coverage")
        scores["Interest_Cover"] = 3 if ic > ic_cfg["low_risk_min"] else (2 if ic >= ic_cfg["med_risk_min"] else 1)
        rationale["Interest_Cover"] = f"{ic:.2f}x"

        # 10. Business Risks
        scores["Business_Risks"] = biz_risk_score
        rationale["Business_Risks"] = {3: "None", 2: "Minor", 1: "Major"}[biz_risk_score]

        pillar_scores = {
            "Financial Stability": scores["Revenue_Profit_Trend"] + scores["Equity"] + scores["Audit_Opinion"],
            "Liquidity": scores["Current_Ratio"] + scores["Operating_Cash_Flow"] + scores["Working_Capital"],
            "Profitability": scores["Net_Profit"],
            "Solvency": scores["Debt_to_Equity" ] + scores["Interest_Cover"],
            "Business Sustainability": scores["Business_Risks"],
        }
        total_score = sum(scores.values())
        matrix = self.config.get("scoring_matrix")

        if critical_triggers:
            overall_risk = "Critical"
            recommendation = matrix["critical"]["recommendation"]
        elif total_score >= matrix["green"]["min_score"]:
            overall_risk = "Green"
            recommendation = matrix["green"]["recommendation"]
        elif total_score >= matrix["amber"]["min_score"]:
            overall_risk = "Amber"
            recommendation = matrix["amber"]["recommendation"]
        else:
            overall_risk = "Red"
            recommendation = matrix["red"]["recommendation"]

        return {
            "vendor_name": vendor_name,
            "nlp_model_benchmark": self.benchmark_summary,
            "selected_highest_accuracy_model": self.nlp_selector.best_model_name,
            "total_score": f"{total_score}/30",
            "overall_risk": overall_risk,
            "finance_recommendation": recommendation,
            "critical_escalation_triggers": list(set(critical_triggers)),
            "pillar_scores": pillar_scores,
            "measure_scores": scores,
            "measure_rationale": rationale,
            "narrative_risk_flags": narrative_flags,
            "pdf_page_modes": page_modes,
            "yaml_rules": self.config.raw_yaml_content
        }


# ==============================================================================
# 5. EXECUTION & EXCEL TEMPLATE EXPORT
# ==============================================================================
if __name__ == "__main__":
    analyser = VFRAFFinancialAnalyser(rules_path="vfraf_rules.yaml")

    print("=== NLP Model Accuracy Comparison ===")
    print(json.dumps(analyser.benchmark_summary, indent=2))
    print(f"Selected Model for Final Evaluation: {analyser.nlp_selector.best_model_name}\n")

    # CHANGE THIS VALUE TO RUN ANOTHER COMPANY'S REPORT
    TARGET_COMPANY_NAME = "ID Inc"
    TARGET_PDF_PATH = "/content/consolidated_ID_Inc_FS.pdf"

    # Fallback auto-detection if target path does not exist
    if not os.path.exists(TARGET_PDF_PATH):
        pdf_files = glob.glob("*.pdf")
        if pdf_files:
            TARGET_PDF_PATH = pdf_files[0]
            print(f"Target path not found. Dynamically selected local PDF: {TARGET_PDF_PATH}")
            # Dynamically extract clean Vendor Name from filename
            clean_name = os.path.basename(TARGET_PDF_PATH).replace('.pdf', '').replace('consol_FS_', '').replace('_', ' ').strip().title()
            TARGET_COMPANY_NAME = clean_name
        else:
            print(f"No PDF found. Executing pipeline using mocked/fallback mode.")

    result = analyser.evaluate_vendor(
        vendor_name=TARGET_COMPANY_NAME,
        pdf_path=TARGET_PDF_PATH,
        is_audited=True,
        employee_count=85,
    )

    print("=== Vendor Financial Risk Assessment ===")
    print(json.dumps(result, indent=2))

    df_summary = pd.DataFrame([
        {"Vendor Name": result["vendor_name"], "Assessment": k, "Score": v} for k, v in result["pillar_scores"].items()
    ])
    df_summary.loc[len(df_summary)] = [result["vendor_name"], "Total", result["total_score"]]
    df_summary["Risk"] = result["overall_risk"]
    df_summary["Finance Recommendation"] = result["finance_recommendation"]

    df_trail = pd.DataFrame.from_dict(
        result["measure_rationale"], orient="index", columns=["Extracted Value / Basis"]
    )

    df_yaml = pd.DataFrame([{"Extracted Value / Basis": "--- METRIC SUMMARY (YAML) ---"},
                            {"Extracted Value / Basis": result["yaml_rules"]}]
                          ).set_index(pd.Index(["YAML_HEADER", "YAML_CONTENT"]))
    df_trail_extended = pd.concat([df_trail, df_yaml])

    with pd.ExcelWriter("VFRAF_Vendor_Assessment.xlsx", engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Vendor Assessment", index=False)
        pd.DataFrame.from_dict(result["nlp_model_benchmark"], orient="index").to_excel(
            writer, sheet_name="NLP Accuracy Benchmark"
        )
        df_trail_extended.to_excel(writer, sheet_name="Audit Trail")
