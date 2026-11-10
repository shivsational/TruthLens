
import hashlib
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from sentence_transformers import CrossEncoder, SentenceTransformer


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024

GOOGLE_API_KEY = os.getenv(
    "GOOGLE_FACT_CHECK_API_KEY", ""
).strip()

GOOGLE_API_URL = (
    "https://factchecktools.googleapis.com/v1alpha1/claims:search"
)

SEMANTIC_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

MAX_CLAIM_LENGTH = 5000
MAX_CLAUSES = 8

API_TIMEOUT_SECONDS = 20
API_PAGE_SIZE = 10
API_MAX_PAGES = 2

SIMILARITY_THRESHOLD = 0.50
HIGH_SIMILARITY_THRESHOLD = 0.72

MIN_TOKEN_OVERLAP = 0.12
MIN_RELATED_TOKEN_OVERLAP = 0.20

NLI_EQUIVALENCE_THRESHOLD = 0.60
NLI_CONTRADICTION_THRESHOLD = 0.60

# Model output order:
# 0 = contradiction
# 1 = entailment
# 2 = neutral

NLI_LABELS = (
    "contradiction",
    "entailment",
    "neutral"
)


# ==================================================
# 2. Text processing configuration
# ==================================================

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "to", "of", "in", "on",
    "at", "by", "for", "from", "with", "and", "or",
    "but", "that", "this", "these", "those", "it",
    "its", "as", "after", "before", "during", "about",
    "into", "than", "then", "there", "their", "they",
    "them", "he", "she", "we", "you", "i", "has",
    "have", "had", "do", "does", "did", "can",
    "could", "will", "would", "may", "might",
    "should", "also"
}


# Lightweight clause-splitting vocabulary.
# This is not a full grammatical parser.

CLAUSE_VERBS = {
    "is", "are", "am", "was", "were", "be",
    "been", "being", "has", "have", "had",
    "does", "do", "did", "can", "could",
    "will", "would", "may", "might", "should",
    "must",

    "revolves", "revolve", "orbits", "orbit",
    "rotates", "rotate", "contains", "contain",
    "causes", "cause", "produces", "produce",
    "increases", "increase", "decreases", "decrease",
    "prevents", "prevent", "reduces", "reduce",
    "creates", "create", "equals", "equal",
    "measures", "measure", "weighs", "weigh",
    "occur", "occurs", "happens", "happen",
    "happened", "won", "wins", "win",
    "lost", "lose", "loses", "grows", "grow",
    "gives", "give", "takes", "take",
    "supports", "support", "contradicts",
    "contradict", "proves", "prove",
    "shows", "show", "suggests", "suggest",
    "requires", "require", "exists", "exist",
    "consists", "consist", "includes", "include",
    "becomes", "become", "became", "remains",
    "remain", "runs", "run", "flows", "flow",
    "makes", "make", "made", "preclude",
    "caused", "produced", "increased", "decreased",
    "reduced", "created", "measured", "weighed",
    "shown"
}

PRONOUN_SUBJECTS = {
    "i", "you", "he", "she", "it",
    "we", "they", "there"
}


# ==================================================
# 3. Load machine-learning models
# ==================================================

@lru_cache(maxsize=1)
def get_semantic_model():
    """Load and reuse the semantic similarity model."""

    return SentenceTransformer(
        SEMANTIC_MODEL_NAME
    )


@lru_cache(maxsize=1)
def get_nli_model():
    """Load and reuse the Natural Language Inference model."""

    return CrossEncoder(
        NLI_MODEL_NAME,
        max_length=256
    )


# ==================================================
# 4. Convert NLI logits into probabilities
# ==================================================

def softmax_scores(logits):
    """Convert three finite NLI logits into probabilities."""

    values = [
        float(value)
        for value in logits
    ]

    if (
        len(values) != len(NLI_LABELS)
        or not all(math.isfinite(v) for v in values)
    ):
        raise ValueError(
            "NLI model returned invalid scores."
        )

    maximum = max(values)

    exponentials = [
        math.exp(value - maximum)
        for value in values
    ]

    total = sum(exponentials)

    if not math.isfinite(total) or total <= 0:
        raise ValueError(
            "NLI model returned invalid probabilities."
        )

    return [
        value / total
        for value in exponentials
    ]


# ==================================================
# 5. Normalize text
# ==================================================

def normalize_text(value):

    value = str(value or "").lower()

    value = re.sub(
        r"https?://\S+",
        " ",
        value
    )

    value = re.sub(
        r"[^a-z0-9']+",
        " ",
        value
    )

    return re.sub(
        r"\s+",
        " ",
        value
    ).strip()


# ==================================================
# 6. Extract meaningful words
# ==================================================

def content_tokens(value):

    return {
        token
        for token in normalize_text(value).split()
        if len(token) > 2 and token not in STOP_WORDS
    }


# ==================================================
# 7. Identify independent clauses
# ==================================================

def looks_like_independent_clause(text):
    """
    Check whether a phrase appears to contain
    both a subject and a predicate.
    """

    tokens = normalize_text(text).split()

    if len(tokens) < 2:
        return False

    verb_index = next(
        (
            index
            for index, token in enumerate(tokens)
            if (
                token in CLAUSE_VERBS
                or re.fullmatch(
                    r"[a-z]{4,}(ed|ing)",
                    token
                )
            )
        ),
        None
    )

    if verb_index is None or verb_index == 0:
        return False

    subject_tokens = tokens[:verb_index]

    has_content_subject = any(
        token not in STOP_WORDS
        for token in subject_tokens
    )

    has_pronoun_subject = bool(
        subject_tokens
        and subject_tokens[0] in PRONOUN_SUBJECTS
    )

    return (
        has_content_subject
        or has_pronoun_subject
    )


# ==================================================
# 8. Split only genuine independent clauses
# ==================================================

def _split_on_conjunctions(text, pattern):
    """
    Split on a conjunction only when both sides
    appear to be independent clauses.

    This avoids splitting:
        Vaccines are safe and effective.

    It also avoids producing fragments such as:
        Earth orbits the Sun and orbits the Milky Way.
    """

    parts = re.split(
        pattern,
        text,
        flags=re.IGNORECASE
    )

    if len(parts) == 1:
        return [text.strip()]

    output = []

    current = parts[0].strip()

    for index in range(1, len(parts), 2):

        connector = parts[index]

        right = parts[index + 1].strip()

        if (
            looks_like_independent_clause(current)
            and looks_like_independent_clause(right)
        ):

            output.append(current)

            current = right

        else:

            current = (
                f"{current} {connector} {right}"
            ).strip()

    if current:
        output.append(current)

    return output


# ==================================================
# 9. Compound-claim detection
# ==================================================

def split_compound_claim(text):
    """
    Split obvious independent assertions.

    Handles:
        Separate sentences.
        Semicolons.
        Independent clauses joined by and/or.
        Independent clauses joined by but/whereas/while.

    This remains a heuristic splitter, not a full
    natural-language parser.
    """

    text = str(text or "").strip()

    if not text:
        return []

    sentence_parts = re.split(
        r";+|(?<=[.!?])\s+",
        text
    )

    clauses = []

    for sentence in sentence_parts:

        sentence = sentence.strip(
            " \t\r\n;:"
        )

        if not sentence:
            continue

        # Split contrast connectors first.

        contrast_parts = _split_on_conjunctions(
            sentence,
            r"\s+(but|whereas|while|however)\s+"
        )

        for contrast_part in contrast_parts:

            conjunction_parts = _split_on_conjunctions(
                contrast_part,
                r"\s+(and|or)\s+"
            )

            clauses.extend(
                part.strip(" ,;:")
                for part in conjunction_parts
                if part.strip(" ,;:")
            )

    # Remove repeated assertions.

    unique = []

    seen = set()

    for clause in clauses:

        key = normalize_text(clause)

        if key and key not in seen:

            seen.add(key)

            unique.append(clause)

    # Do not silently discard claims when the input
    # contains more clauses than the processing limit.

    if len(unique) > MAX_CLAUSES:
        return [text]

    return unique or [text]


# ==================================================
# 10. Find one-to-one clause mappings
# ==================================================

def find_clause_mapping(matrix, target_relation):
    """
    Find a complete one-to-one mapping for all clauses.

    Different clause counts remain inconclusive.
    This prevents one review from being incorrectly
    treated as covering several separate assertions.
    """

    row_count = len(matrix)

    if row_count == 0:
        return None

    column_count = (
        len(matrix[0])
        if matrix
        else 0
    )

    if row_count != column_count:
        return None

    def search(row, used_columns, mapping):

        if row == row_count:
            return mapping.copy()

        candidates = [

            index

            for index, pair in enumerate(matrix[row])

            if (
                index not in used_columns
                and pair["relation"] == target_relation
            )

        ]

        candidates.sort(
            key=lambda index: matrix[row][index]["confidence"],
            reverse=True
        )

        for column in candidates:

            used_columns.add(column)

            mapping.append((row, column))

            result = search(
                row + 1,
                used_columns,
                mapping
            )

            if result is not None:
                return result

            mapping.pop()

            used_columns.remove(column)

        return None

    return search(0, set(), [])


# ==================================================
# 11. Compare claims using NLI
# ==================================================

@lru_cache(maxsize=512)
def compare_claims_nli(
    submitted_claim,
    reviewed_claim
):
    """
    Compare claims in both directions.

    NLI labels:
        contradiction
        entailment
        neutral

    Equivalent requires complete mutual entailment.
    Contradiction requires complete opposing coverage.
    Partial matches remain related.
    """

    model = get_nli_model()

    submitted_clauses = split_compound_claim(
        submitted_claim
    )

    reviewed_clauses = split_compound_claim(
        reviewed_claim
    )

    if (
        not submitted_clauses
        or not reviewed_clauses
    ):

        return {

            "relation": "related",

            "confidence": 0.0,

            "coverageComplete": False,

            "submittedClauses": submitted_clauses,

            "reviewedClauses": reviewed_clauses,

            "clauseComparisons": []

        }

    pairs = []

    for submitted_clause in submitted_clauses:

        for reviewed_clause in reviewed_clauses:

            pairs.append((
                reviewed_clause,
                submitted_clause
            ))

            pairs.append((
                submitted_clause,
                reviewed_clause
            ))

    predictions = model.predict(
        pairs,
        apply_softmax=False,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    if hasattr(predictions, "tolist"):
        predictions = predictions.tolist()

    expected_count = (
        len(submitted_clauses)
        * len(reviewed_clauses)
        * 2
    )

    if len(predictions) != expected_count:

        raise ValueError(
            "Unexpected NLI prediction count."
        )

    matrix = []

    prediction_index = 0

    for _submitted_clause in submitted_clauses:

        row = []

        for _reviewed_clause in reviewed_clauses:

            forward = softmax_scores(
                predictions[prediction_index]
            )

            reverse = softmax_scores(
                predictions[prediction_index + 1]
            )

            prediction_index += 2

            entailment = min(
                forward[1],
                reverse[1]
            )

            contradiction = min(
                forward[0],
                reverse[0]
            )

            neutral = max(
                forward[2],
                reverse[2]
            )

            if (
                entailment >= NLI_EQUIVALENCE_THRESHOLD
                and entailment > contradiction
            ):

                relation = "equivalent"

                confidence = entailment

            elif (
                contradiction >= NLI_CONTRADICTION_THRESHOLD
                and contradiction > entailment
            ):

                relation = "contradiction"

                confidence = contradiction

            else:

                relation = "related"

                confidence = neutral

            row.append({

                "relation": relation,

                "confidence": round(
                    confidence,
                    4
                ),

                "entailment": round(
                    entailment,
                    4
                ),

                "contradiction": round(
                    contradiction,
                    4
                ),

                "neutral": round(
                    neutral,
                    4
                )

            })

        matrix.append(row)

    equivalent_mapping = find_clause_mapping(
        matrix,
        "equivalent"
    )

    contradiction_mapping = find_clause_mapping(
        matrix,
        "contradiction"
    )

    if equivalent_mapping is not None:

        relation = "equivalent"

        selected_mapping = equivalent_mapping

    elif contradiction_mapping is not None:

        relation = "contradiction"

        selected_mapping = contradiction_mapping

    else:

        relation = "related"

        selected_mapping = []

    if selected_mapping:

        confidence = min(
            matrix[row][column]["confidence"]
            for row, column in selected_mapping
        )

    else:

        confidence = max(
            (
                pair["neutral"]
                for row in matrix
                for pair in row
            ),
            default=0.0
        )

    clause_comparisons = []

    for row_index, submitted_clause in enumerate(
        submitted_clauses
    ):

        for column_index, reviewed_clause in enumerate(
            reviewed_clauses
        ):

            clause_comparisons.append({

                "submittedClause": submitted_clause,

                "reviewedClause": reviewed_clause,

                **matrix[row_index][column_index]

            })

    return {

        "relation": relation,

        "confidence": round(
            confidence,
            4
        ),

        "coverageComplete": relation in {
            "equivalent",
            "contradiction"
        },

        "submittedClauses": submitted_clauses,

        "reviewedClauses": reviewed_clauses,

        "clauseComparisons": clause_comparisons

    }


# ==================================================
# 12. Google Fact Check API with pagination
# ==================================================

@lru_cache(maxsize=128)
def search_fact_checks(claim):
    """
    Fetch up to two pages of Google Fact Check results.

    Cache identical assertion searches.
    """

    collected = []

    page_token = None

    for _page_number in range(API_MAX_PAGES):

        params = {

            "key": GOOGLE_API_KEY,

            "query": claim,

            "languageCode": "en",

            "pageSize": API_PAGE_SIZE

        }

        if page_token:

            params["pageToken"] = page_token

        response = requests.get(

            GOOGLE_API_URL,

            params=params,

            timeout=API_TIMEOUT_SECONDS

        )

        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, dict):

            raise ValueError(
                "Unexpected fact-check API response."
            )

        page_claims = payload.get("claims") or []

        if not isinstance(page_claims, list):

            raise ValueError(
                "Unexpected claims field in API response."
            )

        collected.extend(page_claims)

        page_token = payload.get("nextPageToken")

        if not page_token:
            break

    return collected


# ==================================================
# 13. Keyword overlap and lexical similarity
# ==================================================

def token_overlap(query, candidate):

    query_tokens = content_tokens(query)

    candidate_tokens = content_tokens(candidate)

    if not query_tokens or not candidate_tokens:
        return 0.0

    return (
        len(query_tokens & candidate_tokens)
        / len(query_tokens)
    )


def lexical_similarity(query, candidate):

    query_tokens = content_tokens(query)

    candidate_tokens = content_tokens(candidate)

    if not query_tokens or not candidate_tokens:
        return 0.0

    union = query_tokens | candidate_tokens

    return (
        len(query_tokens & candidate_tokens)
        / len(union)
        if union
        else 0.0
    )


# ==================================================
# 14. Better claim relevance matching
# ==================================================

def check_relevance(query, candidate):
    """
    First-stage retrieval filtering.

    Semantic similarity measures relatedness,
    not factual correctness.
    """

    overlap = token_overlap(
        query,
        candidate
    )

    lexical = lexical_similarity(
        query,
        candidate
    )

    if (
        not normalize_text(query)
        or not normalize_text(candidate)
    ):

        return {

            "score": 0.0,

            "semanticScore": None,

            "tokenOverlap": overlap,

            "lexicalSimilarity": lexical,

            "relevant": False,

            "modelAvailable": True

        }

    try:

        model = get_semantic_model()

        embeddings = model.encode(
            [query, candidate],
            convert_to_tensor=True
        )

        semantic = float(
            model.similarity(
                embeddings[0:1],
                embeddings[1:2]
            ).item()
        )

        if not math.isfinite(semantic):

            raise ValueError(
                "Semantic model returned an invalid score."
            )

        combined = (
            0.80 * semantic
            + 0.20 * lexical
        )

        relevant = (

            semantic >= SIMILARITY_THRESHOLD

            and (

                overlap >= MIN_TOKEN_OVERLAP

                or semantic >= HIGH_SIMILARITY_THRESHOLD

            )

        )

        return {

            "score": round(combined, 4),

            "semanticScore": round(semantic, 4),

            "tokenOverlap": round(overlap, 4),

            "lexicalSimilarity": round(lexical, 4),

            "relevant": relevant,

            "modelAvailable": True

        }

    except Exception:

        app.logger.exception(
            "Semantic model unavailable; using lexical fallback."
        )

        relevant = (
            overlap >= 0.35
            and lexical >= 0.15
        )

        return {

            "score": round(lexical, 4),

            "semanticScore": None,

            "tokenOverlap": round(overlap, 4),

            "lexicalSimilarity": round(lexical, 4),

            "relevant": relevant,

            "modelAvailable": False

        }


# ==================================================
# 15. Interpret publisher-provided ratings
# ==================================================


def rating_direction(rating):
    """
    Interpret clear publisher ratings.

    Ambiguous or negated ratings remain unclassified.
    """

    text = normalize_text(rating)

    if not text:
        return None

    ambiguous_phrases = (

        "not false",
        "not incorrect",
        "not inaccurate",
        "not accurate",
        "not correct",
        "not verified",
        "not confirmed",
        "not proven",
        "not established",
        "not entirely true",
        "not exactly true",
        "half true",
        "partly true",
        "partially true",
        "partly false",
        "partially false",
        "mixture",
        "mixed",
        "unproven",
        "unverified",
        "needs context",
        "out of context",
        "no evidence",
        "insufficient evidence",
        "inconclusive",
        "cannot be verified",
        "cannot verify",
        "misleading"

    )

    if any(
        phrase in text
        for phrase in ambiguous_phrases
    ):
        return None

    if re.search(r"\bnot\s+true\b", text):
        return "false"

    false_terms = (
        "pants on fire",
        "mostly false",
        "false",
        "incorrect",
        "inaccurate",
        "fake",
        "wrong"
    )

    true_terms = (
        "mostly true",
        "true",
        "correct",
        "accurate",
        "verified",
        "confirmed"
    )

    has_false = any(
        re.search(rf"\b{re.escape(term)}\b", text)
        for term in false_terms
    )

    has_true = any(
        re.search(rf"\b{re.escape(term)}\b", text)
        for term in true_terms
    )

    # Conflicting rating terminology is inconclusive.

    if has_false and has_true:
        return None

    if has_false:
        return "false"

    if has_true:
        return "true"

    return None


# ==================================================
# 16. Evidence classification
# ==================================================


def classify_evidence(
    rating,
    claim_relation,
    precise_contradiction=False
):
    """
    Interpret publisher ratings based on the relationship
    between the submitted and reviewed propositions.
    """

    if claim_relation == "related":

        return {
            "classification": "related",
            "classificationLabel": "Related / inconclusive",
            "explanation": (
                "The statements concern a related topic, "
                "but the model could not establish that "
                "they make the same factual assertion."
            )
        }

    if claim_relation not in {
        "equivalent",
        "contradiction"
    }:

        return {
            "classification": "related",
            "classificationLabel": "Related / inconclusive",
            "explanation": (
                "The relationship between the statements "
                "is uncertain."
            )
        }

    if (
        claim_relation == "contradiction"
        and not precise_contradiction
    ):

        return {
            "classification": "related",
            "classificationLabel": "Related / inconclusive",
            "explanation": (
                "The statements appear to oppose each other, "
                "but their wording or scope differs too much "
                "to safely interpret the publisher's rating."
            )
        }

    direction = rating_direction(rating)

    if direction is None:

        return {
            "classification": "related",
            "classificationLabel": "Related / inconclusive",
            "explanation": (
                "The publisher's rating is missing or ambiguous."
            )
        }

    # Same proposition: use the publisher's rating directly.
    # Opposing proposition: invert the publisher's rating.

    if claim_relation == "equivalent":

        supports_submission = direction == "true"

        if supports_submission:

            return {
                "classification": "supporting",
                "classificationLabel": "Supports the submitted claim",
                "explanation": (
                    "The publisher rated the same proposition "
                    "as true or accurate. Check the original "
                    "review and its scope."
                )
            }

        return {
            "classification": "contradicting",
            "classificationLabel": "Contradicts the submitted claim",
            "explanation": (
                "The publisher rated the same proposition "
                "as false or inaccurate. Check the original "
                "review and its scope."
            )
        }

    # The reviewed proposition contradicts the submission.

    if direction == "false":

        return {
            "classification": "supporting",
            "classificationLabel": "Supports the submitted claim",
            "explanation": (
                "The publisher rated the opposing proposition "
                "as false or inaccurate. This is consistent "
                "with the submitted claim, provided both "
                "propositions have the same scope."
            )
        }

    return {
        "classification": "contradicting",
        "classificationLabel": "Contradicts the submitted claim",
        "explanation": (
            "The publisher rated the opposing proposition "
            "as true or accurate. This conflicts with the "
            "submitted claim, provided both propositions "
            "have the same scope."
        )
    }



# ==================================================
# 17. Validate source URLs
# ==================================================

def safe_http_url(value):

    if not isinstance(value, str):
        return ""

    value = value.strip()

    try:

        parsed = urlparse(value)

    except ValueError:

        return ""

    if (
        parsed.scheme in {"http", "https"}
        and parsed.netloc
    ):

        return value

    return ""


# ==================================================
# 18. Generate review identity for duplicates
# ==================================================

def review_identity(review, reviewed_claim):

    publisher_data = (
        review.get("publisher") or {}
    )

    if not isinstance(publisher_data, dict):

        publisher_data = {}

    url = safe_http_url(
        review.get("url", "")
    ).rstrip("/").lower()

    if url:

        identity_text = url

    else:

        identity_text = "|".join((

            normalize_text(
                publisher_data.get("name", "")
            ),

            normalize_text(
                review.get("title", "")
            ),

            normalize_text(
                review.get("textualRating", "")
            ),

            normalize_text(reviewed_claim)

        ))

    return hashlib.sha256(
        identity_text.encode("utf-8")
    ).hexdigest()


# ==================================================
# 19. Build and classify fact-check results
# ==================================================

def build_results(
    submitted_claim,
    api_claims
):

    results = []

    seen_reviews = set()

    model_available = True
    nli_available = True

    for item in api_claims:

        if not isinstance(item, dict):
            continue

        reviewed_claim = str(
            item.get("text") or ""
        ).strip()

        if not reviewed_claim:
            continue

        # Stage 1: semantic relevance.

        match = check_relevance(
            submitted_claim,
            reviewed_claim
        )

        model_available = (
            model_available
            and match["modelAvailable"]
        )

        if not match["relevant"]:
            continue

        claim_key = normalize_text(
            reviewed_claim
        )

        if not claim_key:
            continue

        # Stage 2: NLI comparison.

        try:

            relation_info = compare_claims_nli(
                submitted_claim,
                reviewed_claim
            )

            claim_relation = relation_info["relation"]

        except Exception:

            app.logger.exception(
                "NLI model failed to compare claims."
            )

            nli_available = False

            relation_info = {

                "relation": "related",

                "confidence": 0.0,

                "coverageComplete": False,

                "submittedClauses": split_compound_claim(
                    submitted_claim
                ),

                "reviewedClauses": split_compound_claim(
                    reviewed_claim
                ),

                "clauseComparisons": []

            }

            claim_relation = "related"

        # Filter weak neutral matches.

        if (
            claim_relation == "related"
            and match["tokenOverlap"] < MIN_RELATED_TOKEN_OVERLAP
        ):

            continue

        precise_contradiction = (

            claim_relation == "contradiction"

            and relation_info.get(
                "coverageComplete",
                False
            )

            and relation_info.get(
                "confidence",
                0.0
            ) >= NLI_CONTRADICTION_THRESHOLD

        )

        clean_reviews = []

        claim_reviews = (
            item.get("claimReview") or []
        )

        if not isinstance(claim_reviews, list):

            claim_reviews = []

        # Process publisher reviews.

        for review in claim_reviews:

            if not isinstance(review, dict):
                continue

            publisher_data = (
                review.get("publisher") or {}
            )

            if not isinstance(publisher_data, dict):

                publisher_data = {}

            shaped = {

                "publisher": str(
                    publisher_data.get("name")
                    or "Unknown publisher"
                )[:200],

                "rating": str(
                    review.get("textualRating")
                    or "No rating provided"
                )[:300],

                "title": str(
                    review.get("title")
                    or "Fact-check review"
                )[:500],

                "url": safe_http_url(
                    review.get("url", "")
                ),

                "reviewDate": str(
                    review.get("reviewDate") or ""
                )[:40]

            }

            # Remove duplicates.

            identity = review_identity(
                review,
                reviewed_claim
            )

            if identity in seen_reviews:
                continue

            seen_reviews.add(identity)

            # Classify evidence.

            evidence = classify_evidence(
                shaped["rating"],
                claim_relation,
                precise_contradiction
            )

            shaped.update(evidence)

            clean_reviews.append(shaped)

        # Merge duplicate reviewed claims.

        existing = next(

            (
                result
                for result in results
                if normalize_text(result["text"]) == claim_key
            ),

            None

        )

        if existing:

            existing["reviews"].extend(
                clean_reviews
            )

            continue

        # Match description.

        if claim_relation == "equivalent":

            match_type = "Same proposition"

        elif claim_relation == "contradiction":

            match_type = "Opposing proposition"

        else:

            match_type = (
                "Related topic — proposition differs or is uncertain"
            )

        results.append({

            "text": reviewed_claim[:2000],

            "claimant": str(
                item.get("claimant") or ""
            )[:200],

            "claimDate": str(
                item.get("claimDate") or ""
            )[:40],

            "reviews": clean_reviews,

            "matchType": match_type,

            "claimRelation": claim_relation,

            "claimAnalysis": {

                "submittedClauses": relation_info.get(
                    "submittedClauses", []
                ),

                "reviewedClauses": relation_info.get(
                    "reviewedClauses", []
                ),

                "clauseComparisons": [

                    {

                        "submittedClause": pair["submittedClause"],

                        "reviewedClause": pair["reviewedClause"],

                        "relation": pair["relation"],

                        "confidence": pair["confidence"]

                    }

                    for pair in relation_info.get(
                        "clauseComparisons", []
                    )

                ]

            },

            "relationConfidence": relation_info.get(
                "confidence",
                0.0
            ),

            "semanticSimilarity": match["semanticScore"],

            "relevanceScore": match["score"],

            "tokenOverlap": match["tokenOverlap"]

        })

    results.sort(
        key=lambda result: result["relevanceScore"],
        reverse=True
    )

    return (
        results,
        model_available,
        nli_available
    )


# ==================================================
# 20. Separate evidence from related information
# ==================================================

def split_result_groups(results):
    """
    Supporting and contradicting reviews are placed
    in the evidence group.

    Related and inconclusive reviews are kept separate.
    """

    evidence_results = []
    related_results = []

    evidence_labels = {
        "supporting",
        "contradicting"
    }

    for result in results:

        reviews = result.get(
            "reviews",
            []
        )

        if not isinstance(reviews, list):
            reviews = []

        evidence_reviews = [

            review

            for review in reviews

            if (
                isinstance(review, dict)
                and review.get("classification") in evidence_labels
            )

        ]

        related_reviews = [

            review

            for review in reviews

            if (
                not isinstance(review, dict)
                or review.get("classification") not in evidence_labels
            )

        ]

        if evidence_reviews:

            evidence_results.append({

                **result,

                "reviews": evidence_reviews

            })

        if related_reviews:

            related_results.append({

                **result,

                "reviews": related_reviews

            })

    return evidence_results, related_results


# ==================================================
# 21. Search and assess every submitted assertion
# ==================================================

def search_and_analyze_assertions(submitted_claim):

    clauses = (
        split_compound_claim(submitted_claim)
        or [submitted_claim]
    )

    assertions = []

    all_results = []
    all_evidence_results = []
    all_related_results = []

    search_failures = []

    model_available = True
    nli_available = True

    successful_searches = 0

    for index, clause in enumerate(clauses, start=1):

        record = {

            "index": index,

            "text": clause,

            "status": "not_found",

            "searchCompleted": False,

            "searchError": None,

            "evidenceResults": [],

            "relatedResults": []

        }

        # Search Google independently for each assertion.

        try:

            api_claims = search_fact_checks(clause)

            successful_searches += 1

            record["searchCompleted"] = True

        except requests.Timeout:

            message = (
                "The fact-check service timed out "
                "while searching this assertion."
            )

            record.update(
                status="search_failed",
                searchError=message
            )

            search_failures.append({

                "index": index,

                "text": clause,

                "kind": "timeout",

                "message": message

            })

            assertions.append(record)

            continue

        except requests.HTTPError as exc:

            code = getattr(
                exc.response,
                "status_code",
                None
            )

            if code == 429:

                message = (
                    "The fact-check service rate limit was reached."
                )

            elif code in (401, 403):

                message = (
                    "The fact-check service rejected "
                    "the API key or its permissions."
                )

            else:

                message = (
                    "The fact-check service returned "
                    "an error for this assertion."
                )

            record.update(
                status="search_failed",
                searchError=message
            )

            search_failures.append({

                "index": index,

                "text": clause,

                "kind": "http_error",

                "statusCode": code,

                "message": message

            })

            assertions.append(record)

            continue

        except (
            requests.RequestException,
            ValueError
        ) as exc:

            message = (
                "Could not retrieve fact-checks "
                "for this assertion."
            )

            record.update(
                status="search_failed",
                searchError=message
            )

            search_failures.append({

                "index": index,

                "text": clause,

                "kind": "request_error",

                "message": message

            })

            app.logger.warning(
                "Fact-check search failed for assertion %s: %s",
                index,
                type(exc).__name__
            )

            assertions.append(record)

            continue

        # Analyze retrieved claims against this assertion.

        try:

            (
                results,
                clause_model_available,
                clause_nli_available

            ) = build_results(
                clause,
                api_claims
            )

            model_available = (
                model_available
                and clause_model_available
            )

            nli_available = (
                nli_available
                and clause_nli_available
            )

            for result in results:

                result["assertionIndex"] = index

                result["matchedSubmittedClause"] = clause

            evidence_results, related_results = (
                split_result_groups(results)
            )

        except Exception:

            app.logger.exception(
                "Could not process results for assertion %s.",
                index
            )

            record.update(

                status="processing_failed",

                searchError=(
                    "Retrieved reviews could not be analyzed "
                    "for this assertion."
                )

            )

            assertions.append(record)

            continue

        # Assign assertion-level evidence coverage.

        record["evidenceResults"] = evidence_results

        record["relatedResults"] = related_results

        if evidence_results:

            record["status"] = "evidence_found"

        elif related_results:

            record["status"] = "related_only"

        else:

            record["status"] = "not_found"

        assertions.append(record)

        all_results.extend(results)

        all_evidence_results.extend(evidence_results)

        all_related_results.extend(related_results)

    return {

        "assertions": assertions,

        "results": all_results,

        "evidenceResults": all_evidence_results,

        "relatedResults": all_related_results,

        "searchFailures": search_failures,

        "successfulSearches": successful_searches,

        "modelAvailable": model_available,

        "nliAvailable": nli_available

    }


# ==================================================
# 22. Serve the frontend
# ==================================================

@app.get("/")
def home():

    return send_from_directory(
        str(FRONTEND_DIR),
        "index.html"
    )


# ==================================================
# 23. Handle oversized requests
# ==================================================

@app.errorhandler(413)
def request_too_large(_error):

    return jsonify({

        "error": (
            "Request is too large. "
            "Please shorten your claim."
        )

    }), 413


# ==================================================
# 24. Analyze submitted claims
# ==================================================

@app.post("/api/analyze")
def analyze_claim():

    # Validate request content type.

    if not request.is_json:

        return jsonify({

            "error": "Send the claim as a JSON request."

        }), 415

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({

            "error": (
                "Invalid JSON body. "
                "Please submit a valid claim."
            )

        }), 400

    raw_claim = data.get("claim")

    if not isinstance(raw_claim, str):

        return jsonify({

            "error": "Claim must be text."

        }), 400

    # Normalize whitespace.

    claim = re.sub(
        r"\s+",
        " ",
        raw_claim
    ).strip()

    # Input validation.

    if not claim:

        return jsonify({

            "error": "Please enter a claim."

        }), 400

    if len(claim) > MAX_CLAIM_LENGTH:

        return jsonify({

            "error": (
                f"Please keep your claim under "
                f"{MAX_CLAIM_LENGTH:,} characters."
            )

        }), 400

    if len(content_tokens(claim)) < 2:

        return jsonify({

            "error": (
                "Please enter a meaningful claim "
                "with at least two words."
            )

        }), 400

    if not GOOGLE_API_KEY:

        return jsonify({

            "error": (
                "Fact-check service is not configured. "
                "Check GOOGLE_FACT_CHECK_API_KEY "
                "in your .env file."
            )

        }), 503

    # Run assertion-level analysis.

    try:

        analysis = search_and_analyze_assertions(
            claim
        )

    except Exception:

        app.logger.exception(
            "Unexpected claim analysis failure."
        )

        return jsonify({

            "error": (
                "The claim could not be analyzed. "
                "Please try again."
            )

        }), 500

    assertions = analysis["assertions"]

    results = analysis["results"]

    evidence_results = analysis["evidenceResults"]

    related_results = analysis["relatedResults"]

    search_failures = analysis["searchFailures"]

    total_assertions = len(assertions)

    # Handle complete search failure.

    if (
        total_assertions
        and analysis["successfulSearches"] == 0
        and search_failures
    ):

        first_failure = search_failures[0]

        http_status = (
            504
            if first_failure["kind"] == "timeout"
            else 502
        )

        return jsonify({

            "error": first_failure["message"],

            "assertions": assertions,

            "coverage": {

                "totalAssertions": total_assertions,

                "coveredAssertions": 0,

                "relatedOnlyAssertions": 0,

                "notFoundAssertions": 0,

                "failedAssertions": len(search_failures),

                "coveragePercent": 0

            }

        }), http_status

    # ----------------------------------------
    # Calculate evidence coverage
    # ----------------------------------------

    evidence_count = sum(
        assertion["status"] == "evidence_found"
        for assertion in assertions
    )

    related_count = sum(
        assertion["status"] == "related_only"
        for assertion in assertions
    )

    not_found_count = sum(
        assertion["status"] == "not_found"
        for assertion in assertions
    )

    failed_count = sum(

        assertion["status"] in {
            "search_failed",
            "processing_failed"
        }

        for assertion in assertions

    )

    coverage_percent = (

        round(
            evidence_count / total_assertions * 100,
            1
        )

        if total_assertions

        else 0.0

    )

    # ----------------------------------------
    # Overall evidence status
    # ----------------------------------------

    if (
        total_assertions
        and evidence_count == total_assertions
        and failed_count == 0
    ):

        evidence_status = "fully_covered"

        message = (
            "Published reviews were found for every "
            "identified assertion. Review the original "
            "sources and publisher ratings before "
            "drawing conclusions."
        )

    elif evidence_count > 0:

        evidence_status = "partially_covered"

        message = (
            f"Published reviews addressing {evidence_count} "
            f"of {total_assertions} identified assertions "
            "were found. The remaining assertions are "
            "shown separately as related, unreviewed "
            "or unavailable."
        )

    elif failed_count > 0:

        evidence_status = "search_incomplete"

        message = (
            "Some assertion searches could not be completed. "
            "Do not interpret missing results as evidence "
            "that the claims have not been reviewed."
        )

    elif related_count > 0:

        evidence_status = "related_only"

        message = (
            "Published information about related topics "
            "was found, but no sufficiently conclusive review "
            "was identified as supporting or contradicting "
            "the submitted assertions."
        )

    else:

        evidence_status = "no_match"

        message = (
            "No sufficiently relevant published fact-checks "
            "were found for the identified assertions. "
            "This does not mean the claim is true or false; "
            "it may simply not have been reviewed or indexed."
        )

    status = (

        "results_found"

        if evidence_results or related_results

        else "no_match"

    )

    # ----------------------------------------
    # Generate warnings
    # ----------------------------------------

    warnings = []

    if not analysis["modelAvailable"]:

        warnings.append(
            "The semantic similarity model is unavailable. "
            "Conservative keyword-based fallback matching was used."
        )

    if not analysis["nliAvailable"]:

        warnings.append(
            "The NLI model is unavailable. Potential matches "
            "are classified as related/inconclusive rather "
            "than receiving automatic evidence labels."
        )

    if (
        search_failures
        and analysis["successfulSearches"] > 0
    ):

        warnings.append(
            f"{len(search_failures)} assertion search(es) "
            "could not be completed. Check the "
            "assertion-level status below."
        )

    # ----------------------------------------
    # Coverage summary
    # ----------------------------------------

    coverage = {

        "totalAssertions": total_assertions,

        "coveredAssertions": evidence_count,

        "relatedOnlyAssertions": related_count,

        "notFoundAssertions": not_found_count,

        "failedAssertions": failed_count,

        "coveragePercent": coverage_percent

    }

    # ----------------------------------------
    # Final JSON response
    # ----------------------------------------

    return jsonify({

        "status": status,

        "evidenceStatus": evidence_status,

        "query": claim,

        "message": message,

        "coverage": coverage,

        "assertions": assertions,

        # Backward compatibility.

        "results": results,

        "evidenceResults": evidence_results,

        "relatedResults": related_results,

        "searchFailures": search_failures,

        "matchingMode": (

            "semantic_and_nli"

            if (
                analysis["modelAvailable"]
                and analysis["nliAvailable"]
            )

            else "fallback"

        ),

        "warning": (
            " ".join(warnings)
            if warnings
            else None
        )

    })


# ==================================================
# 25. Start Flask development server
# ==================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
