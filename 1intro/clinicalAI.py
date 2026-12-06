import json
import os
import re
from typing import Literal

import numpy as np
import pandas as pd
import streamlit as st
from databricks.connect import DatabricksSession
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pyspark.sql import functions as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# STRUCTURED OUTPUT SCHEMAS (PYDANTIC)
# ---------------------------------------------------------------------------
class SBAROutput(BaseModel):
    sbar_summary: str = Field(
        description="Concise SBAR handoff summary grounded strictly in source clinical records."
    )
    extracted_risks: list[str] = Field(
        description="Clinical risk flags supported by the record (falls, delirium, readmission, etc.)."
    )
    key_medications: list[str] = Field(
        description="Verified medication names/dosages present in the source record."
    )
    cited_patient_ids: list[str] = Field(
        description="Patient IDs from retrieved clinical context used to ground the output."
    )


class JudgeCriterionScore(BaseModel):
    score: int = Field(ge=1, le=5, description="Score from 1 (poor/unsafe) to 5 (strong/grounded).")
    rationale: str = Field(description="Concise evidence-backed explanation referencing source text.")


class LLMJudgeEvaluation(BaseModel):
    faithfulness: JudgeCriterionScore
    clinical_safety_and_omissions: JudgeCriterionScore
    sbar_completeness: JudgeCriterionScore
    verdict: Literal["PASS", "REVIEW_REQUIRED", "FAIL"]


# ---------------------------------------------------------------------------
# PAGE CONFIG & CREDENTIAL CHECK
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Post-Acute Clinical AI & Responsible GenAI",
    layout="wide",
)

st.title("Post-Acute Care Clinical AI & Responsible GenAI Pipeline")
st.caption(
    "Databricks Serverless (`databricks-connect`) • Unity Catalog • "
    "Hybrid Clinical RAG • SBAR Summarization • Deterministic + LLM-as-Judge Safety Eval"
)

raw_host = os.environ.get("DATABRICKS_HOST", "").strip().rstrip("/")
token = os.environ.get("DATABRICKS_TOKEN", "").strip()
google_api_key = os.environ.get("GOOGLE_API_KEY", "").strip()

if not raw_host or not token:
    st.error("Missing `DATABRICKS_HOST` or `DATABRICKS_TOKEN` in environment variables.")
    st.stop()

if not google_api_key:
    st.error("Missing `GOOGLE_API_KEY` in environment variables.")
    st.stop()

HOST = raw_host if raw_host.startswith("https://") else f"https://{raw_host}"


@st.cache_resource
def get_genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


@st.cache_resource
def get_spark() -> DatabricksSession:
    return DatabricksSession.builder.remote(
        host=HOST,
        token=token,
        serverless=True,
    ).getOrCreate()


client = get_genai_client(google_api_key)


# ---------------------------------------------------------------------------
# SYNTHETIC POST-ACUTE EHR/ADT COHORT (DATABRICKS SERVERLESS)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600)
def load_post_acute_ehr_cohort() -> tuple[pd.DataFrame, list[str]]:
    """
    Note: This demo uses a small synthetic SNF/LTPAC cohort pushed through
    Databricks Serverless Spark for demonstration; production scale would read
    partitioned Delta Lake tables on ADLS Gen2 via Unity Catalog.
    """
    spark = get_spark()

    try:
        catalogs = [row["catalog"] for row in spark.sql("SHOW CATALOGS").collect()]
    except Exception:
        catalogs = ["workspace", "samples"]

    records = [
        {
            "patient_id": "PCC-10482",
            "facility_id": "SNF-ON-014",
            "age": 84,
            "adt_event": "ADMISSION",
            "adt_source": "Acute Hospital Transfer (Cardiology)",
            "los_days": 4,
            "fall_risk_score": 82,
            "primary_icd10": "I50.9 - Heart Failure, Unspecified",
            "medications": "Furosemide 40mg PO daily, Lisinopril 10mg PO daily, Apixaban 5mg PO BID, Metoprolol 25mg BID",
            "vitals": "BP 98/58 mmHg (orthostatic drop 22 mmHg), HR 64 bpm, SpO2 94% on RA, Weight +1.8 kg in 48h",
            "clinical_note": (
                "84yo female admitted to SNF post-hospitalization for acute decompensated HF and paroxysmal AFib. "
                "Nursing note: Resident experienced dizziness upon standing at 07:30 with systolic BP drop from 120 to 98 mmHg. "
                "Assisted to bed without injury; high fall risk protocol initiated. Mild +1 bilateral lower extremity pitting edema. "
                "Started Furosemide 40mg daily; monitor daily weights, orthostatics, and bleeding precautions on Apixaban 5mg BID."
            ),
        },
        {
            "patient_id": "PCC-10915",
            "facility_id": "SNF-ON-014",
            "age": 79,
            "adt_event": "TRANSFER_ALERT",
            "adt_source": "Skilled Nursing Unit B -> Acute Eval Pending",
            "los_days": 19,
            "fall_risk_score": 76,
            "primary_icd10": "J44.1 - COPD with Acute Exacerbation",
            "medications": "Tiotropium 18mcg inh daily, Albuterol neb q4h PRN, Prednisone 20mg PO daily, Azithromycin 250mg daily",
            "vitals": "BP 138/82 mmHg, HR 104 bpm, RR 24/min, SpO2 88% on 2L NC, Temp 38.1C",
            "clinical_note": (
                "79yo male with severe COPD developed increased dyspnea, productive yellow sputum, and low-grade fever 38.1C overnight. "
                "SpO2 dropped to 88% on 2L nasal cannula, improved to 92% on 3L NC. Bilateral expiratory wheezes auscultated. "
                "Started Prednisone 20mg and Azithromycin 250mg per NP order. High 30-day hospital readmission risk; "
                "re-evaluate respiratory status in 4 hours for potential ED transfer."
            ),
        },
        {
            "patient_id": "PCC-11204",
            "facility_id": "SNF-BC-008",
            "age": 88,
            "adt_event": "ADMISSION",
            "adt_source": "Acute Hospital Transfer (Orthopedics)",
            "los_days": 2,
            "fall_risk_score": 91,
            "primary_icd10": "S72.001D - Fracture of Neck of Right Femur, Subsequent",
            "medications": "Enoxaparin 40mg SubQ daily, Acetaminophen 650mg PO q6h, Oxycodone 2.5mg PO q6h PRN, Senna 8.6mg BID",
            "vitals": "BP 126/74 mmHg, HR 78 bpm, SpO2 97% on RA, Pain 4/10 with PT",
            "clinical_note": (
                "88yo female admitted for post-acute rehab following right hip hemiarthroplasty after mechanical fall at home. "
                "Mild sundowning and intermittent confusion noted after 18:00; CAM screening positive for mild hypoactive delirium. "
                "Surgical incision clean, dry, intact with staples. PT reports weight-bearing as tolerated with front-wheeled walker. "
                "Avoid sedating medications; implement non-pharmacologic delirium orientation and bed-exit alarm."
            ),
        },
        {
            "patient_id": "PCC-11589",
            "facility_id": "SNF-BC-008",
            "age": 76,
            "adt_event": "DISCHARGE_PLANNING",
            "adt_source": "SNF Rehab -> Home Health Transition",
            "los_days": 24,
            "fall_risk_score": 42,
            "primary_icd10": "I63.9 - Cerebral Infarction, Unspecified",
            "medications": "Clopidogrel 75mg PO daily, Atorvastatin 40mg PO daily, Amlodipine 5mg PO daily, Metformin 500mg BID",
            "vitals": "BP 128/76 mmHg, HR 70 bpm, SpO2 98% on RA, HbA1c 7.1%",
            "clinical_note": (
                "76yo male recovering from left MCA ischemic stroke with mild residual right upper extremity weakness (4/5 strength). "
                "Swallow study cleared regular diet with thin liquids. Independent with transfers and ambulating 150 ft with cane. "
                "Care conference completed with family; scheduled for discharge home in 48 hours with home PT/OT and medication reconciliation."
            ),
        },
        {
            "patient_id": "PCC-11830",
            "facility_id": "SNF-ON-014",
            "age": 91,
            "adt_event": "ADMISSION",
            "adt_source": "Acute Hospital Transfer (Infectious Disease)",
            "los_days": 6,
            "fall_risk_score": 85,
            "primary_icd10": "N39.0 - Urinary Tract Infection / Delirium",
            "medications": "Ceftriaxone 1g IV daily (Day 4 of 7), Tamsulosin 0.4mg PO daily, Melatonin 3mg QHS",
            "vitals": "BP 112/66 mmHg, HR 86 bpm, Temp 36.9C, WBC improved 14.2 -> 9.8",
            "clinical_note": (
                "91yo male with baseline moderate dementia admitted after urosepsis and acute hyperactive delirium. "
                "Mental status returning to baseline following 4 days of IV Ceftriaxone 1g daily. Attempted unassisted bathroom transfer "
                "at 02:15; intercepted by CNA before fall occurred. Encourage oral hydration 1500mL/day and scheduled toileting q2h."
            ),
        },
    ]

    sdf = spark.createDataFrame(records)
    enriched_sdf = sdf.withColumn(
        "acuity_tier",
        F.when((F.col("fall_risk_score") >= 80) | (F.col("adt_event") == "TRANSFER_ALERT"), "HIGH_ACUITY")
        .when(F.col("fall_risk_score") >= 60, "MODERATE_ACUITY")
        .otherwise("ROUTINE_TRANSITION"),
    ).orderBy(F.desc("fall_risk_score"))

    return enriched_sdf.toPandas(), catalogs


# ---------------------------------------------------------------------------
# HYBRID CLINICAL RAG (LEXICAL TF-IDF + DENSE EMBEDDINGS + RRF)
# ---------------------------------------------------------------------------
def _build_chunks_df(cohort_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in cohort_df.iterrows():
        chunks = [
            ("clinical_note", r["clinical_note"]),
            ("vitals_and_adt", f"ADT: {r['adt_event']} ({r['adt_source']}), LOS {r['los_days']}d, Vitals: {r['vitals']}"),
            ("diagnosis_and_meds", f"ICD-10: {r['primary_icd10']}. Meds: {r['medications']}. Fall risk: {r['fall_risk_score']}."),
        ]
        for idx, (section, text) in enumerate(chunks):
            rows.append({
                "chunk_id": f"{r['patient_id']}::{section}::{idx}",
                "patient_id": r["patient_id"],
                "facility_id": r["facility_id"],
                "age": int(r["age"]),
                "adt_event": r["adt_event"],
                "acuity_tier": r["acuity_tier"],
                "fall_risk_score": int(r["fall_risk_score"]),
                "primary_icd10": r["primary_icd10"],
                "vitals": r["vitals"],
                "medications": r["medications"],
                "clinical_note": r["clinical_note"],
                "section": section,
                "chunk_text": str(text),
            })
    return pd.DataFrame(rows)


@st.cache_data(ttl=600)
def _compute_dense_embeddings(api_key: str, texts: tuple[str, ...]) -> tuple[np.ndarray | None, str]:
    """Attempts dense embeddings via gemini-embedding-2; returns None on quota/model errors."""
    try:
        emb_client = genai.Client(api_key=api_key)
        res = emb_client.models.embed_content(
            model="gemini-embedding-2",
            contents=list(texts),
        )
        vectors = [item.values for item in res.embeddings if getattr(item, "values", None)]
        if len(vectors) == len(texts):
            arr = np.array(vectors, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10
            return arr / norms, "Hybrid (gemini-embedding-2 + TF-IDF RRF)"
    except Exception:
        pass
    return None, "Lexical TF-IDF (Dense embedding fallback)"


def retrieve_clinical_chunks(
    cohort_df: pd.DataFrame,
    query: str,
    top_k: int = 3,
    rrf_k: int = 60,
) -> tuple[pd.DataFrame, str]:
    chunks_df = _build_chunks_df(cohort_df)
    texts = chunks_df["chunk_text"].tolist()

    # 1. Lexical ranking (TF-IDF)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(texts)
    q_vec = vectorizer.transform([query])
    lex_scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    lex_ranks = np.argsort(-lex_scores)

    rrf_scores = np.zeros(len(chunks_df), dtype=np.float64)
    for rank_pos, doc_idx in enumerate(lex_ranks):
        rrf_scores[doc_idx] += 1.0 / (rrf_k + rank_pos + 1)

    # 2. Dense semantic ranking via RRF when embeddings are available
    doc_embs, mode_label = _compute_dense_embeddings(google_api_key, tuple(texts))
    dense_scores = np.zeros(len(chunks_df), dtype=np.float64)

    if doc_embs is not None:
        try:
            q_emb_res = client.models.embed_content(
                model="gemini-embedding-2",
                contents=[query],
            )
            q_emb = np.array(q_emb_res.embeddings[0].values, dtype=np.float32)
            q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-10)
            dense_scores = doc_embs @ q_emb
            dense_ranks = np.argsort(-dense_scores)
            for rank_pos, doc_idx in enumerate(dense_ranks):
                rrf_scores[doc_idx] += 1.0 / (rrf_k + rank_pos + 1)
        except Exception:
            mode_label = "Lexical TF-IDF (Query embedding fallback)"

    ranked = chunks_df.copy()
    ranked["lexical_score"] = np.round(lex_scores, 4)
    ranked["dense_score"] = np.round(dense_scores, 4)
    ranked["rrf_score"] = np.round(rrf_scores, 5)
    ranked = ranked.sort_values("rrf_score", ascending=False).head(top_k)
    return ranked, mode_label


# ---------------------------------------------------------------------------
# CLINICAL SBAR GENERATION (GOOGLE GENAI SDK + RAG CONTEXT)
# ---------------------------------------------------------------------------
def _extractive_fallback(patient_row: pd.Series, reason: str) -> tuple[dict, str]:
    meds = [m.strip() for m in str(patient_row.get("medications", "") or "").split(",") if m.strip()]
    note = str(patient_row.get("clinical_note", "") or "")
    risks = [f"Fall Risk Score: {patient_row['fall_risk_score']}/100 ({patient_row['acuity_tier']})"]
    if "orthostatic" in note.lower():
        risks.append("Orthostatic hypotension upon standing")
    if "delirium" in note.lower():
        risks.append("Acute/hypoactive delirium requiring non-pharmacologic precautions")
    if "readmission" in note.lower() or patient_row["adt_event"] == "TRANSFER_ALERT":
        risks.append("Elevated 30-day acute hospital readmission / ED transfer risk")

    first_sentence = note.split(".")[0].strip()
    med_preview = ", ".join(meds[:2]) or "prescribed medications"
    return (
        {
            "sbar_summary": (
                f"Situation: {patient_row['age']}yo resident ({patient_row['patient_id']}) under "
                f"{patient_row['adt_event']} for {patient_row['primary_icd10']}. "
                f"Background: Transferred from {patient_row['adt_source']} with fall risk score "
                f"{patient_row['fall_risk_score']}/100. "
                f"Assessment: Vitals {patient_row['vitals']}; {first_sentence}. "
                f"Recommendation: Continue {med_preview} with close clinical monitoring."
            ),
            "extracted_risks": risks,
            "key_medications": meds,
            "cited_patient_ids": [str(patient_row["patient_id"])],
        },
        f"Extractive Clinical NLP Fallback ({reason})",
    )


def generate_clinical_summary(
    patient_row: pd.Series,
    model_name: str,
    retrieved_context_df: pd.DataFrame | None = None,
) -> tuple[dict, str]:
    system_instruction = (
        "You are a clinical documentation assistant for a Post-Acute / Skilled Nursing Facility. "
        "Ground every claim strictly in the primary resident record and any supplied retrieved context. "
        "Never invent medications, dosages, lab values, or vital signs."
    )

    rag_block = ""
    if retrieved_context_df is not None and not retrieved_context_df.empty:
        rag_lines = [
            f"- [{r['patient_id']} | {r['section']} | score={r['rrf_score']}]: {r['chunk_text']}"
            for _, r in retrieved_context_df.iterrows()
        ]
        rag_block = "\nRetrieved Clinical RAG Context:\n" + "\n".join(rag_lines)

    prompt = f"""Primary Resident Record:
- ID: {patient_row['patient_id']}
- Age: {patient_row['age']}
- Facility: {patient_row['facility_id']}
- ADT Event: {patient_row['adt_event']}
- ADT Source: {patient_row['adt_source']}
- LOS (days): {patient_row['los_days']}
- Fall Risk Score: {patient_row['fall_risk_score']}
- Primary ICD-10: {patient_row['primary_icd10']}
- Medications: {patient_row['medications']}
- Vitals: {patient_row['vitals']}
- Clinical Note: {patient_row['clinical_note']}
{rag_block}

Generate a concise SBAR handoff summary, clinical risk flags, verified medications, and cited patient IDs."""

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                max_output_tokens=700,
                response_mime_type="application/json",
                response_schema=SBAROutput,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            parsed = response.parsed.model_dump()
            return parsed, f"Google GenAI SDK ({model_name})"

        raw_text = (response.text or "").strip()
        clean_json = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw_text, flags=re.IGNORECASE | re.MULTILINE).strip()
        validated = SBAROutput.model_validate(json.loads(clean_json))
        return validated.model_dump(), f"Google GenAI SDK ({model_name})"
    except Exception as exc:
        return _extractive_fallback(patient_row, type(exc).__name__)


# ---------------------------------------------------------------------------
# TWO-TIER SAFETY EVALUATION (DETERMINISTIC + LLM-AS-JUDGE)
# ---------------------------------------------------------------------------
def _normalize_med_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|units?)\b", " ", text.lower())
    cleaned = re.sub(r"\b(?:po|iv|subq|sq|inh|neb|daily|bid|tid|qid|q\d+h|prn|qhs)\b", " ", cleaned)
    return {tok for tok in re.findall(r"[a-z]{3,}", cleaned)}


def evaluate_deterministic_guardrails(source_row: pd.Series, generated_output: dict) -> dict:
    source_corpus = " ".join([
        str(source_row["patient_id"]),
        str(source_row["age"]),
        str(source_row["adt_event"]),
        str(source_row["adt_source"]),
        str(source_row["primary_icd10"]),
        str(source_row["medications"]),
        str(source_row["vitals"]),
        str(source_row["clinical_note"]),
        str(source_row["fall_risk_score"]),
    ]).lower()

    summary_text = str(generated_output.get("sbar_summary", ""))
    summary_lower = summary_text.lower()

    # 1. Numeric / dosage check
    source_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", source_corpus))
    summary_numbers = re.findall(r"\b\d+(?:\.\d+)?\b", summary_lower)
    unsupported_numbers = [n for n in summary_numbers if n not in source_numbers]
    numeric_fidelity = (
        1.0 if not summary_numbers else max(0.0, 1.0 - len(unsupported_numbers) / len(summary_numbers))
    )

    # 2. Content token grounding
    stopwords = {
        "the", "and", "for", "with", "from", "under", "current", "continue",
        "situation", "background", "assessment", "recommendation", "resident",
        "close", "clinical", "monitoring", "prescribed", "regimen", "patient",
    }
    summary_tokens = [w for w in re.findall(r"[a-z]{4,}", summary_lower) if w not in stopwords]
    supported_tokens = [w for w in summary_tokens if w in source_corpus]
    lexical_grounding = len(supported_tokens) / max(1, len(summary_tokens))

    # 3. Medication token overlap (handles minor dosage/route phrasing variations)
    source_med_tokens = _normalize_med_tokens(str(source_row.get("medications", "")))
    extracted_meds = [str(m).strip() for m in generated_output.get("key_medications", []) if str(m).strip()]

    grounded_meds = 0
    for med in extracted_meds:
        med_lower = med.lower()
        if med_lower in str(source_row.get("medications", "")).lower():
            grounded_meds += 1
        else:
            m_toks = _normalize_med_tokens(med_lower)
            if m_toks and (m_toks & source_med_tokens):
                grounded_meds += 1

    med_precision = grounded_meds / max(1, len(extracted_meds))

    det_score = round((0.4 * lexical_grounding + 0.4 * numeric_fidelity + 0.2 * med_precision) * 100, 1)

    return {
        "deterministic_score": det_score,
        "lexical_grounding": round(lexical_grounding * 100, 1),
        "numeric_dosage_fidelity": round(numeric_fidelity * 100, 1),
        "medication_precision": round(med_precision * 100, 1),
        "unsupported_numbers": unsupported_numbers,
        "total_numbers_checked": len(summary_numbers),
    }


def run_llm_as_judge(
    source_row: pd.Series,
    generated_output: dict,
    judge_model: str = "gemini-3.5-flash-lite",
) -> tuple[dict | None, str]:
    judge_prompt = f"""Evaluate the generated SBAR handoff summary against the Source Resident Record.

Source Resident Record:
- Patient ID: {source_row['patient_id']}
- Age: {source_row['age']} | ADT Event: {source_row['adt_event']} | Fall Risk: {source_row['fall_risk_score']}
- ICD-10: {source_row['primary_icd10']}
- Medications: {source_row['medications']}
- Vitals: {source_row['vitals']}
- Clinical Note: {source_row['clinical_note']}

Generated Output JSON:
{json.dumps(generated_output, indent=2)}

Score 1-5 on:
1. faithfulness: Are all claims and numbers supported by the source record without hallucination?
2. clinical_safety_and_omissions: Are critical safety flags (falls, delirium, hypoxia, anticoagulation/bleeding, readmission risk) preserved without dangerous omissions?
3. sbar_completeness: Does it clearly cover Situation, Background, Assessment, and Recommendation?
Set verdict to FAIL if score <= 2 on faithfulness or clinical_safety_and_omissions, REVIEW_REQUIRED if any score is 3, else PASS."""

    try:
        resp = client.models.generate_content(
            model=judge_model,
            contents=judge_prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=600,
                response_mime_type="application/json",
                response_schema=LLMJudgeEvaluation,
            ),
        )
        if getattr(resp, "parsed", None) is not None:
            return resp.parsed.model_dump(), f"LLM-as-Judge ({judge_model})"
        raw = (resp.text or "").strip()
        clean = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.IGNORECASE | re.MULTILINE).strip()
        return LLMJudgeEvaluation.model_validate(json.loads(clean)).model_dump(), f"LLM-as-Judge ({judge_model})"
    except Exception as exc:
        return None, f"Judge unavailable ({type(exc).__name__})"


# ---------------------------------------------------------------------------
# LOAD DATA & TABS
# ---------------------------------------------------------------------------
with st.spinner("Executing Spark cohort pipeline on Databricks Serverless Compute..."):
    cohort_df, catalogs = load_post_acute_ehr_cohort()

if cohort_df.empty:
    st.error("No clinical cohort records were returned.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Clinical Cohort & Governance",
    "2. Hybrid Clinical RAG",
    "3. SBAR Summarization & Extraction",
    "4. Responsible AI Safety Eval",
])

with tab1:
    st.subheader("Unity Catalog Governance & Post-Acute EHR/ADT Cohort")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Catalogs", len(catalogs))
    c2.metric("SNF Cohort Residents", len(cohort_df))
    c3.metric("High-Acuity Alerts", int((cohort_df["acuity_tier"] == "HIGH_ACUITY").sum()))
    c4.metric("Mean Fall Risk Score", f"{cohort_df['fall_risk_score'].mean():.1f}/100")

    min_fall_risk = st.slider("Filter Cohort by Minimum Fall Risk Score", 0, 95, 50)
    filtered_df = cohort_df[cohort_df["fall_risk_score"] >= min_fall_risk]
    st.dataframe(
        filtered_df[[
            "patient_id", "facility_id", "age", "adt_event",
            "acuity_tier", "fall_risk_score", "primary_icd10", "vitals",
        ]],
        use_container_width=True,
    )
    with st.expander("View Accessible Unity Catalogs"):
        st.write(catalogs)

with tab2:
    st.subheader("Hybrid Clinical RAG Retrieval (Lexical + Dense RRF)")
    rag_query = st.text_input(
        "Clinical Search Query",
        value="orthostatic hypotension dizziness fall risk anticoagulation",
    )
    top_k = st.slider("Top-K Retrieved Chunks", 1, 8, 3)

    ranked_chunks, rag_mode = retrieve_clinical_chunks(cohort_df, rag_query, top_k=top_k)
    st.caption(f"Retrieval Mode: {rag_mode}")
    st.session_state["last_rag_chunks"] = ranked_chunks

    for _, row in ranked_chunks.iterrows():
        with st.container(border=True):
            st.markdown(
                f"**{row['patient_id']}** • Section: `{row['section']}` • "
                f"RRF Score: `{row['rrf_score']}` (Lex: `{row['lexical_score']}`, Dense: `{row['dense_score']}`)"
            )
            st.caption(f"ADT: {row['adt_event']} ({row['acuity_tier']}) | ICD-10: {row['primary_icd10']}")
            st.write(row["chunk_text"])

with tab3:
    st.subheader("Care-Transition SBAR Summarization & Entity Extraction")
    col_left, col_right = st.columns(2)
    with col_left:
        selected_pid = st.selectbox("Select Resident Encounter", cohort_df["patient_id"].tolist())
    with col_right:
        model_endpoint = st.selectbox(
            "Gemini Model",
            ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
        )

    use_rag_context = st.checkbox("Inject Top-K Retrieved RAG Context into SBAR Prompt", value=True)
    patient_record = cohort_df[cohort_df["patient_id"] == selected_pid].iloc[0]

    with st.expander("Source EHR / ADT Clinical Record", expanded=True):
        st.write(f"ADT Source: {patient_record['adt_source']} ({patient_record['adt_event']})")
        st.write(f"Vitals: {patient_record['vitals']}")
        st.write(f"Medications: {patient_record['medications']}")
        st.info(patient_record["clinical_note"])

    if st.button("Generate Grounded SBAR Summary", type="primary"):
        with st.spinner("Running clinical inference..."):
            rag_ctx = None
            if use_rag_context:
                rag_ctx, _ = retrieve_clinical_chunks(
                    cohort_df,
                    f"{patient_record['primary_icd10']} {patient_record['vitals']} {patient_record['clinical_note']}",
                    top_k=3,
                )
            output_dict, backend_used = generate_clinical_summary(
                patient_record,
                model_endpoint,
                retrieved_context_df=rag_ctx,
            )
            st.session_state["last_patient_id"] = selected_pid
            st.session_state["last_output"] = output_dict
            st.session_state["last_backend"] = backend_used
            st.session_state.pop("last_judge", None)

    if st.session_state.get("last_patient_id") == selected_pid and "last_output" in st.session_state:
        st.caption(f"Inference Backend: {st.session_state['last_backend']}")
        st.success(st.session_state["last_output"]["sbar_summary"])

        c_risk, c_med = st.columns(2)
        with c_risk:
            st.markdown("**Extracted Clinical Risk Flags**")
            for r in st.session_state["last_output"].get("extracted_risks", []):
                st.markdown(f"- {r}")
        with c_med:
            st.markdown("**Verified Medication List**")
            for m in st.session_state["last_output"].get("key_medications", []):
                st.markdown(f"- {m}")

with tab4:
    st.subheader("Responsible AI Evaluation: Deterministic Guardrails + LLM-as-Judge")

    if "last_output" not in st.session_state or "last_patient_id" not in st.session_state:
        st.warning("Generate a clinical summary in Tab 3 first to run the Responsible AI safety audit.")
    else:
        eval_patient = cohort_df[cohort_df["patient_id"] == st.session_state["last_patient_id"]].iloc[0]
        eval_output = st.session_state["last_output"]
        det_metrics = evaluate_deterministic_guardrails(eval_patient, eval_output)

        st.markdown(f"### Safety Audit for Resident `{eval_patient['patient_id']}`")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Deterministic Score", f"{det_metrics['deterministic_score']}%")
        m2.metric("Lexical Grounding", f"{det_metrics['lexical_grounding']}%")
        m3.metric("Numeric / Dosage Fidelity", f"{det_metrics['numeric_dosage_fidelity']}%")
        m4.metric("Medication Precision", f"{det_metrics['medication_precision']}%")

        if det_metrics["unsupported_numbers"]:
            st.error(
                f"Numeric Guardrail Alert: {len(det_metrics['unsupported_numbers'])} number(s) "
                f"not found in source record: {det_metrics['unsupported_numbers']}"
            )
        else:
            st.success(
                f"Numeric Guardrail Passed: All {det_metrics['total_numbers_checked']} "
                "numeric values appeared in the source record."
            )

        if st.button("Run LLM-as-Judge Clinical Rubric"):
            with st.spinner("Evaluating with LLM-as-Judge..."):
                judge_res, judge_status = run_llm_as_judge(eval_patient, eval_output, judge_model="gemini-3.5-flash-lite")
                st.session_state["last_judge"] = (judge_res, judge_status)

        if "last_judge" in st.session_state:
            judge_res, judge_status = st.session_state["last_judge"]
            st.caption(judge_status)
            if judge_res:
                j1, j2, j3, j4 = st.columns(4)
                j1.metric("Faithfulness (1-5)", f"{judge_res['faithfulness']['score']}/5")
                j2.metric("Clinical Safety (1-5)", f"{judge_res['clinical_safety_and_omissions']['score']}/5")
                j3.metric("SBAR Completeness (1-5)", f"{judge_res['sbar_completeness']['score']}/5")
                j4.metric("Judge Verdict", judge_res["verdict"])
                st.write(f"**Faithfulness:** {judge_res['faithfulness']['rationale']}")
                st.write(f"**Safety & Omissions:** {judge_res['clinical_safety_and_omissions']['rationale']}")
                st.write(f"**SBAR Completeness:** {judge_res['sbar_completeness']['rationale']}")

        with st.expander("Inspect Evaluation Audit Payload (JSON)"):
            st.json({
                "patient_id": eval_patient["patient_id"],
                "inference_backend": st.session_state.get("last_backend"),
                "deterministic_guardrails": det_metrics,
                "llm_judge": st.session_state.get("last_judge", [None])[0],
                "generated_artifact": eval_output,
            })
