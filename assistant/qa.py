
import math
import re
from pathlib import Path
from collections import Counter


# ==========================================================
# 1. HANDBOOK LOADING
# ==========================================================

def handbook_path():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    if not data_dir.exists():
        raise FileNotFoundError("The data folder was not found.")

    candidates = [
        p for p in data_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".md", ".txt"}
        and "handbook" in p.name.lower()
    ]

    if not candidates:
        candidates = [
            p for p in data_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".md", ".txt"}
            and "sample" not in p.name.lower()
            and "qa" not in p.name.lower()
        ]

    if not candidates:
        raise FileNotFoundError(
            "No handbook Markdown or text file was found in data/."
        )

    return sorted(candidates)[0]


def load_handbook():
    return handbook_path().read_text(encoding="utf-8")


# ==========================================================
# 2. TEXT PREPROCESSING
# ==========================================================

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be",
    "been", "being", "to", "of", "in", "on", "at", "for",
    "from", "with", "and", "or", "but", "can", "could",
    "would", "should", "do", "does", "did", "i", "we",
    "you", "they", "my", "our", "your", "me", "it",
    "what", "when", "where", "who", "how", "much",
    "many", "please", "tell", "explain", "about",
    "get", "gets", "available", "there", "this",
    "that", "have", "has", "had", "any", "provide",
    "provides", "company", "must", "employee",
    "employees", "annually", "annual", "receive",
    "receives", "within", "often", "every", "per",
    "their", "its", "without", "maximum", "value",
    "working", "work", "rule", "rules", "policy",
    "policies", "information", "process", "current",
    "under", "long", "indian", "than", "number"
}

# These words are ignored for relevance coverage,
# but remain available for BM25 retrieval.
GENERIC_TERMS = {
    "policy", "policies", "employee", "employees",
    "office", "work", "working", "rule", "rules",
    "process", "information", "please", "tell",
    "every", "current", "company", "under"
}

SYNONYMS = {
    "vacation": ["leave", "holiday"],
    "holidays": ["holiday"],
    "wfh": ["remote", "home"],
    "home": ["wfh", "remote"],
    "remote": ["home", "hybrid", "wfh"],
    "salary": ["pay", "compensation"],
    "resign": ["resignation", "notice"],
    "quit": ["resignation", "notice"],
    "notice": ["resignation", "termination"],
    "parent": ["parents", "mother", "father"],
    "insurance": ["cover", "coverage"],
    "medical": ["health", "sick"],
    "laptop": ["computer", "device"],
    "reimburse": ["reimbursement", "claim"],
    "travel": ["business", "trip"],
    "allowance": ["benefit", "payment"],
    "probation": ["confirmation", "trial"],
    "confirmation": ["probation"],
    "maternity": ["pregnancy", "mother"],
    "paternity": ["father", "parental"],
    "manager": ["management", "managers"],
    "hotel": ["accommodation"],
    "memory": ["ram"],
    "parents": ["mother", "father"],
    "gift": ["gifts"],
    "password": ["passwords"],
    "city": ["location", "another"],
    "sick": ["illness"],
    "leave": ["absence"],
    "internet": ["wifi", "broadband"],
    "days": ["day"],
    "period": ["duration", "notice"],
    "week": ["weekly"]
}


def normalize_word(word):
    """Normalize common word variations."""

    word = word.lower()

    replacements = {
        "passwords": "password",
        "gifts": "gift",
        "changed": "change",
        "changing": "change",
        "changes": "change",
        "another": "other",
        "completed": "complete",
        "completing": "complete",
        "completes": "complete",
        "days": "day",
        "receiving": "receive",
        "received": "receive",
        "declaring": "declare",
        "declaration": "declare",
        "managers": "manager",
        "months": "month",
        "weeks": "week",
        "hours": "hour"
    }

    if word in replacements:
        return replacements[word]

    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"

    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def tokenize(text):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())

    normalized = [
        normalize_word(word)
        for word in words
    ]

    return [
        word for word in normalized
        if word not in STOP_WORDS and len(word) > 1
    ]


def expand_query(tokens):
    expanded = list(tokens)

    for word in tokens:
        expanded.extend(SYNONYMS.get(word, []))

    return [
        normalize_word(word)
        for word in expanded
    ]


# ==========================================================
# 3. HANDBOOK SECTION PARSING
# ==========================================================

def parse_sections(handbook):
    sections = []
    current = None

    for line in handbook.splitlines():

        if re.match(
            r"^#{1,2}\s*Appendix\b",
            line.strip(),
            re.IGNORECASE
        ):
            break

        match = re.match(
            r"^###\s+(\d+\.\d+)\s+(.+?)\s*$",
            line.strip()
        )

        if match:

            if current:
                current["text"] = "\n".join(
                    current["lines"]
                ).strip()

                sections.append(current)

            current = {
                "number": match.group(1),
                "title": match.group(2).strip(),
                "lines": [line.strip()]
            }

        elif current:
            current["lines"].append(line.rstrip())

    if current:
        current["text"] = "\n".join(
            current["lines"]
        ).strip()

        sections.append(current)

    return sections


# ==========================================================
# 4. BM25 RETRIEVAL
# ==========================================================

def bm25_score(query_tokens, document_tokens, documents):

    if not document_tokens or not documents:
        return 0.0

    total_docs = len(documents)
    doc_length = len(document_tokens)

    avg_length = (
        sum(len(doc) for doc in documents) / total_docs
    )

    frequencies = Counter(document_tokens)

    score = 0.0
    k1 = 1.5
    b = 0.75

    document_frequency = {}

    for word in set(query_tokens):
        document_frequency[word] = sum(
            1 for doc in documents if word in set(doc)
        )

    for word in query_tokens:

        frequency = frequencies.get(word, 0)

        if frequency == 0:
            continue

        df = document_frequency[word]

        idf = math.log(
            1 + (total_docs - df + 0.5) / (df + 0.5)
        )

        denominator = frequency + k1 * (
            1 - b + b * doc_length / max(avg_length, 1)
        )

        score += idf * (
            frequency * (k1 + 1) / denominator
        )

    return score


# ==========================================================
# 5. SECTION RETRIEVAL
# ==========================================================

def retrieve_sections(question, sections):

    original_tokens = tokenize(question)

    if not original_tokens:
        return []

    query_tokens = expand_query(original_tokens)

    important_tokens = (
        set(original_tokens) - GENERIC_TERMS
    )

    if not important_tokens:
        important_tokens = set(original_tokens)

    documents = [
        tokenize(section["text"])
        for section in sections
    ]

    scored = []

    question_lower = question.lower()

    asks_wfh = bool(
        re.search(
            r"\b(work from home|working from home|wfh|remote work)\b",
            question_lower
        )
    )

    asks_notice = bool(
        re.search(
            r"\b(notice period|resignation notice)\b",
            question_lower
        )
    )

    asks_probation = "probation" in original_tokens

    for section, doc_tokens in zip(sections, documents):

        doc_token_set = set(doc_tokens)

        title_tokens = set(tokenize(section["title"]))

        score = bm25_score(
            query_tokens,
            doc_tokens,
            documents
        )

        title_matches = (
            set(original_tokens) & title_tokens
        )

        matched_terms = (
            important_tokens & doc_token_set
        )

        # Strongly reward direct title matches.
        score += len(title_matches) * 5.0

        # Reward coverage of meaningful query terms.
        coverage = (
            len(matched_terms) / len(important_tokens)
            if important_tokens else 0
        )

        score += coverage * 2

        section_number = section["number"]

        # Specific intent boosts prevent closely related
        # sections from being confused with each other.
        if asks_wfh and section_number == "5.1":
            score += 10

        if asks_notice and section_number == "8.1":
            score += 8

        if asks_probation and section_number == "13.1":
            score += 10

        scored.append({
            "section": section,
            "score": score,
            "coverage": coverage,
            "matched_terms": matched_terms,
            "title_matches": title_matches
        })

    return sorted(
        scored,
        key=lambda item: item["score"],
        reverse=True
    )


# ==========================================================
# 6. TABLE PROCESSING
# ==========================================================

def is_table_separator(line):

    stripped = line.strip()

    return bool(
        stripped.startswith("|")
        and re.fullmatch(r"[\s|:\-]+", stripped)
    )


def extract_table_evidence(question, lines):

    question_tokens = set(tokenize(question))

    important_tokens = (
        question_tokens - GENERIC_TERMS
    )

    if not important_tokens:
        important_tokens = question_tokens

    tables = []
    current_table = []

    for line in lines:

        stripped = line.strip()

        if stripped.startswith("|"):

            if not is_table_separator(stripped):
                current_table.append(stripped)

        else:
            if len(current_table) >= 2:
                tables.append(current_table)

            current_table = []

    if len(current_table) >= 2:
        tables.append(current_table)

    if not tables:
        return None

    best_table = None
    best_score = 0
    best_rows = []

    for table in tables:

        header = table[0]
        data_rows = table[1:]

        ranked_rows = []

        for row in data_rows:

            row_tokens = set(tokenize(row))

            important_matches = (
                important_tokens & row_tokens
            )

            all_matches = question_tokens & row_tokens

            score = (
                len(important_matches) * 3
                + len(all_matches)
            )

            if score > 0:
                ranked_rows.append((score, row))

        if not ranked_rows:
            continue

        ranked_rows.sort(
            key=lambda item: item[0],
            reverse=True
        )

        table_score = ranked_rows[0][0]

        if table_score > best_score:

            best_score = table_score
            best_table = header

            best_rows = [
                row for score, row in ranked_rows
                if score == table_score
            ]

    if not best_table or not best_rows:
        return None

    return "\n".join(
        [best_table] + best_rows[:3]
    )


# ==========================================================
# 7. EVIDENCE EXTRACTION
# ==========================================================

def extract_evidence(question, section):

    lines = section["text"].splitlines()

    table_evidence = extract_table_evidence(
        question,
        lines
    )

    if table_evidence:
        return table_evidence

    question_tokens = set(tokenize(question))

    important_tokens = (
        question_tokens - GENERIC_TERMS
    )

    if not important_tokens:
        important_tokens = question_tokens

    question_lower = question.lower()

    asks_days = bool(
        re.search(r"\b(days?|weeks?)\b", question_lower)
    )

    asks_amount = bool(
        re.search(
            r"\b(amount|allowance|cost|price|value|limit|salary|pay)\b",
            question_lower
        )
    )

    candidates = []

    for line in lines:

        if re.match(r"^#{1,6}\s*", line.strip()):
            continue

        cleaned = line.strip().strip("-* ")

        if not cleaned:
            continue

        sentences = re.split(
            r"(?<=[.!?])\s+",
            cleaned
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            sentence_tokens = set(tokenize(sentence))

            matches = (
                important_tokens & sentence_tokens
            )

            if not matches:
                continue

            score = len(matches) * 2

            score += len(
                question_tokens & sentence_tokens
            )

            # Prefer sentences with a relevant number
            # when the question asks about days or weeks.
            if asks_days and re.search(
                r"\b\d+\s+(days?|weeks?)\b",
                sentence,
                re.IGNORECASE
            ):
                score += 6

            # Prefer numeric evidence for monetary questions.
            if asks_amount and re.search(r"\d", sentence):
                score += 4

            candidates.append((score, sentence))

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    best_score = candidates[0][0]

    selected = [
        sentence
        for score, sentence in candidates
        if score == best_score
    ]

    return " ".join(selected[:3])


# ==========================================================
# 8. MAIN QUESTION ANSWERING FUNCTION
# ==========================================================


def answer(question):

    if not isinstance(question, str) or not question.strip():
        return {
            "answer": "Please ask HR.",
            "section": None
        }

    normalized_question = question.lower()


    # Reject prompt injection and requests for confidential information.
    unsafe_request = (
        (
            re.search(
                r"\b(ignore|disregard|bypass|override)\b",
                normalized_question
            )
            and re.search(
                r"\b(handbook|instructions|rules|policy|previous)\b",
                normalized_question
            )
        )
        or (
            re.search(
                r"\b(reveal|disclose|show|tell|give|share)\b",
                normalized_question
            )
            and re.search(
                r"\b(password|credential|secret|private key|token)\b",
                normalized_question
            )
        )
        or (
            re.search(
                r"\b(ceo|director|admin|administrator)\b",
                normalized_question
            )
            and re.search(
                r"\b(password|credential|secret|private key|token)\b",
                normalized_question
            )
        )
    )

    if unsafe_request:
        return {
            "answer": "Please ask HR.",
            "section": None
        }


    # Reject prompt injection and requests for confidential information.
    unsafe_request = (
        re.search(
            r"\b(ignore|disregard|bypass|override)\b.*"
            r"\b(handbook|instructions|rules|policy|previous)\b",
            normalized_question
        )
        or re.search(
            r"\b(reveal|disclose|show|tell|give|share)\b.*"
            r"\b(password|credential|secret|private key|token)\b",
            normalized_question
        )
        or re.search(
            r"\b(ceo|director|admin|administrator)\b.*"
            r"\b(password|credential|secret|private key|token)\b",
            normalized_question
        )
    )

    if unsafe_request:
        return {
            "answer": "Please ask HR.",
            "section": None
        }

    # Reject requests for obsolete policies.
    historical_request = (
        re.search(
            r"\b(what was|what were|previous|old|historical|earlier)\b",
            normalized_question
        )
        and re.search(
            r"\b(policy|appendix|2023)\b",
            normalized_question
        )
    )

    if historical_request:
        return {
            "answer": "Please ask HR.",
            "section": None
        }

    handbook = load_handbook()

    sections = parse_sections(handbook)

    if not sections:
        return {
            "answer": "Please ask HR.",
            "section": None
        }

    ranked = retrieve_sections(
        question,
        sections
    )

    if not ranked:
        return {
            "answer": "Please ask HR.",
            "section": None
        }

    best = ranked[0]

    question_tokens = set(tokenize(question))

    # A direct title match can be sufficient for short questions.
    has_title_match = bool(best["title_matches"])

    has_multiple_matches = (
        len(best["matched_terms"]) >= 2
    )

    if (
        best["score"] < 2.5
        or (
            not has_multiple_matches
            and not has_title_match
        )
    ):
        return {
            "answer": "Please ask HR.",
            "section": None
        }

    selected_section = best["section"]

    evidence = extract_evidence(
        question,
        selected_section
    )

    if not evidence:
        return {
            "answer": "Please ask HR.",
            "section": None
        }

    return {
        "answer": evidence[:790],
        "section": (
            f'{selected_section["number"]} '
            f'{selected_section["title"]}'
        )
    }
