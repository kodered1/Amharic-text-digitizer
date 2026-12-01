"""Amharic stemming and TF-IDF search over OCR'd documents (from the Tesseract digitizer).

The HTTP routes live in app.py; this module is plain functions plus the document store.
"""
import ipaddress
import json
import math
import os
import re
import socket
import threading
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests

AMHARIC_STEMMING_DICTIONARY = {
    "ስራዎች": "ስራ",
    "አማራጮች": "አማራጭ",
    "ቴክኖሎጂዎችም": "ቴክኖሎጂ",
    "ርዝመቱ": "ርዝመት",
    "ስፋቱ": "ስፋት",
    "ቁመቱ": "ቁመት",
    "ጥንካሬው": "ጥንካሬ",
    "ቆጣቢነቱ": "ቆጣቢነት",
    "አስተማማኝነቱ": "አስተማማኝነት",
    "አፈፃፀሙ": "አፈፃፀም",
    "ቴክኖሎጂው": "ቴክኖሎጂ",
    "አቅሙ": "አቅም",
    "የፈረስ": "ፈረስ",
    "የመጎተት": "መጎተት",
    "የፊት": "ፊት",
    "የንኪ": "ንኪ",
    "የመሄድ": "መሄድ",
    "ያመነጫል": "ያመነጫ",
    "ይደርሳል": "ይደርሳ",
    "ተመራጭ": "መራጭ",
    "ደህንነትን": "ደህንነት",
    "ከተማም": "ከተማ",
    "መኪኖች": "መኪና",
    "ተሳፋሪዎች": "ተሳፋሪ",
    "ሸክሞች": "ሸክም",
    "መንገዶች": "መንገድ"
}

AMHARIC_STOP_WORDS = {
    "የ", "እና", "ሲሆን", "አለው", "ነኝ", "ነው", "ናቸው", "አላት", "አላቸው", "በ",
    "ወይም", "ለ", "ከ", "ጋር", "ላይ", "ውስጥ", "እንዲሁም", "ወደ", "ግን", "አንተ",
    "እሱ", "እሷ", "እኛ", "እነሱ", "ይህ", "ያ", "እነዚህ", "እነዚያ", "አንድ", "ብቻ",
    "ብዙ", "ይገኛል", "የሚሰራ", "ከፍተኛ"
}


def tokenize_text(text):
    if not isinstance(text, str):
        return []
    # split on whitespace AND Ethiopic punctuation (፠ ፡ ። ፣ ፤ ፥ ፦ ፧ ፨) so marks never stick to words
    words = re.split(r'[\s\u1360-\u1368]+', text)
    tokens = []
    for word in words:
        cleaned = re.sub(r'[^\u1200-\u137F0-9]', '', word)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def remove_stop_words(tokens):
    return [t for t in tokens if t not in AMHARIC_STOP_WORDS]


def stem_tokens(tokens):
    return [AMHARIC_STEMMING_DICTIONARY.get(t, t) for t in tokens]


# Morphology-aware Amharic stemmer.
# Works on fidel syllables = (consonant series, vowel order), not raw characters,
# so it can undo the vowel fusion that happens at suffix boundaries
# (መንገድ + ኦች -> መንገዶች, ቤት + ኡ -> ቤቱ).
# Vowel orders: 0=ä 1=u 2=i 3=a 4=e 5=ə(bare consonant) 6=o 7=labiovelar -wa

def _series(ch):
    return ord(ch) - (ord(ch) - 0x1200) % 8


_CH, _N, _W, _Y, _L, _K, _H, _SH, _B, _D, _S, _NY, _A, _M = (
    _series(c) for c in "ችንውይልክህሽብድስኝአም")

_ETH_PUNCT = "".join(chr(c) for c in range(0x1360, 0x1369))
_PROTECTED = {"ማሽን", "የለም", "አይደለም", "ናቸው", "ሲሆኑ", "ሲሆን", "ስትሆን"}

# (consonant series + vowel order) prefixes, with the minimum syllables that must remain
# unless the remainder is a known stem. Strict for በ/ለ/ከ because many words start with them.
_PREFIXES = [
    ([(_Y, 0)], 2),                       # የ-  genitive
    ([(_S, 5), (_L, 0)], 2),              # ስለ- about
    ([(_A, 5), (_N, 5), (_D, 0)], 3),     # እንደ- like
    ([(_A, 5), (_S, 5), (_K, 0)], 3),     # እስከ- until
    ([(_B, 0)], 3), ([(_L, 0)], 3), ([(_K, 0)], 3),  # በ- ለ- ከ-
]

# (fusing vowel order or None, trailing syllables). First match wins, outer suffixes first.
# Longer tails come before bare -ን, otherwise ችን is eaten as accusative -ን.
_SUFFIX_RULES = [
    (3, [(_CH, 5), (_N, 5)]),             # -(ኣ)ችን  our              ቤታችን / መኪናችን
    (3, [(_CH, 5), (_H, 1)]),             # -(ኣ)ችሁ  your (pl.)
    (3, [(_CH, 0), (_W, 5)]),             # -(ኣ)ቸው  their
    (None, [(_K, 1)]),                    # -ኩ  1sg verb              ሄድኩ
    (1, []),                              # -ኡ  definite / his        ቤቱ -> ቤት
    (6, [(_CH, 5)]),                      # -ኦች plural               መንገዶች -> መንገድ
    (None, [(_N, 5)]),                    # -ን  accusative            ቤትን
]


def _to_syllables(token):
    syl = []
    for ch in token:
        off = ord(ch) - 0x1200
        if not 0 <= off <= 0x15A:
            return None
        syl.append((0x1200 + off - off % 8, off % 8))
    return syl


def _from_syllables(syl):
    return "".join(chr(b + o) for b, o in syl)


def _choose(cands, known):
    for c in cands:
        if _from_syllables(c) in known:
            return c
    return cands[0]


def _fuse(stem, vowel):
    """Undo vowel fusion on the stem-final syllable; returns candidate stems."""
    b, o = stem[-1]
    if o != vowel:
        return []
    c5, c3 = stem[:-1] + [(b, 5)], stem[:-1] + [(b, 3)]
    if vowel == 3:
        return [c5, stem]
    if vowel == 6:
        return [c3, c5] if b == _NY else [c5, c3]
    return [c5]


def _strip_negation(s):
    # አል-...-ም / አይ-...-ም   (አይደርስም -> ደርስ)
    if len(s) >= 5 and s[0] == (_A, 0) and s[1] in ((_L, 5), (_Y, 5)) and s[-1] == (_M, 5):
        return s[2:-1]
    return s


def _strip_prefixes(s, known):
    for _ in range(2):
        for pre, min_rest in _PREFIXES:
            k = len(pre)
            rest = s[k:]
            if s[:k] == pre and len(rest) >= 2 and (
                    len(rest) >= min_rest or _from_syllables(rest) in known):
                s = rest
                break
        else:
            break
    return s


def _strip_one_suffix(s, known, allow_acc=True):
    n = len(s)
    # main-clause -ል / 3pl -ሉ on ይ-/ያ- imperfect (ይደርሳል -> ይደርሳ)
    if n >= 4 and s[0] in ((_Y, 5), (_Y, 3)) and s[-1] in ((_L, 5), (_L, 1)) and s[-2][1] != 5:
        return s[:-1]
    for vowel, tail in _SUFFIX_RULES:
        k = len(tail)
        if n - k < 2 or s[n - k:] != tail:
            continue
        if vowel is None and tail == [(_N, 5)] and not allow_acc:
            continue
        cands = [s[:n - k]] if vowel is None else _fuse(s[:n - k], vowel)
        if cands:
            return _choose(cands, known)
    # glide-initial suffixes after vowel-final stems: -ው (ስራው), -ዋ fem. (W,3)
    if n >= 3 and s[-1] in ((_W, 5), (_W, 3)) and s[-2][1] != 5:
        return s[:-1]
    # labiovelar fem./possessive -wa fused into the last syllable (ቤቷ -> ቤት)
    if n >= 2 and s[-1][1] == 7:
        return s[:-1] + [(s[-1][0], 5)]
    return None


def _strip_suffixes(syl, known):
    allow_acc = True
    for _ in range(4):
        new = _strip_one_suffix(syl, known, allow_acc)
        if new is None:
            break
        if not (syl[-1] == (_N, 5) and new == syl[:-1]):
            allow_acc = False
        syl = new
    return syl


def amharic_stemmer(tokens):
    known = set(AMHARIC_STEMMING_DICTIONARY.values()) | _PROTECTED
    stemmed = []
    for original_token in tokens:
        token = original_token.rstrip(_ETH_PUNCT)
        if token in known:
            stemmed.append(token)
            continue
        syl = _to_syllables(token)
        if syl is None or len(syl) < 2:
            stemmed.append(token)
            continue
        syl = _strip_negation(syl)
        with_prefix = _strip_suffixes(_strip_prefixes(syl, known), known)
        no_prefix = _strip_suffixes(syl, known)
        best = no_prefix if _from_syllables(no_prefix) in known else with_prefix
        stemmed.append(_from_syllables(best))
    return stemmed


def process_text_pipeline(text):
    tokens = tokenize_text(text)
    no_stops = remove_stop_words(tokens)
    dict_stemmed = stem_tokens(no_stops)
    fully_stemmed = amharic_stemmer(dict_stemmed)
    return fully_stemmed


def calculate_cosine_similarity(vec_a, vec_b):
    dot_product = 0.0
    mag_a = 0.0
    mag_b = 0.0

    for term, weight_a in vec_a.items():
        if term in vec_b:
            dot_product += weight_a * vec_b[term]
        mag_a += weight_a ** 2

    for weight_b in vec_b.values():
        mag_b += weight_b ** 2

    mag_a = math.sqrt(mag_a)
    mag_b = math.sqrt(mag_b)

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot_product / (mag_a * mag_b)


MAX_IMAGE_BYTES = 20 * 1024 * 1024


MAX_REDIRECTS = 5


def public_url(url):
    """Raise ValueError unless `url` is http(s) and its host resolves only to public
    addresses, so the server can't be made to fetch localhost, the LAN or cloud metadata."""
    try:
        parsed = urlparse(url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as error:
        raise ValueError("imageUrl must be an http or https URL") from error
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("imageUrl must be an http or https URL")
    try:
        infos = socket.getaddrinfo(parsed.hostname, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError) as error:
        raise ValueError(f"Could not resolve host: {parsed.hostname}") from error
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        if not ip.is_global:
            raise ValueError("imageUrl must point to a public internet address")


def download_image(image_url, destination):
    """Download an http(s) image to a local file, with a size cap. Every redirect hop
    is checked with public_url."""
    # shortcut: requests resolves the host again after the check (DNS rebinding window);
    # pin the checked IP if this API is ever exposed beyond this machine.
    try:
        for _ in range(MAX_REDIRECTS + 1):
            public_url(image_url)
            response = requests.get(image_url, stream=True, timeout=30, allow_redirects=False)
            if not response.is_redirect:
                break
            image_url = urljoin(image_url, response.headers["location"])
            response.close()
        else:
            raise ValueError("Too many redirects")
        response.raise_for_status()
    except requests.RequestException as error:
        raise ValueError(f"Could not download image: {error}") from error

    size = 0
    with open(destination, "wb") as image_file:
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            size += len(chunk)
            if size > MAX_IMAGE_BYTES:
                raise ValueError("Image exceeds the 20 MB limit")
            image_file.write(chunk)

    if size == 0:
        raise ValueError("Downloaded image is empty")


class DocStore:
    """Processed documents ({docId, docName, ocrText, termFrequencies}) in one JSON file.
    A docId that is added again replaces the old entry."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        # a corrupt file raises here rather than being silently overwritten
        self.docs = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def add(self, doc):
        with self.lock:
            self.docs = [d for d in self.docs if d["docId"] != doc["docId"]] + [doc]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.docs, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)   # atomic: a crash never leaves a half-written store


def term_frequencies(text):
    """OCR text -> {stem: count}, the form documents are stored and searched in."""
    counts = {}
    for token in process_text_pipeline(text):
        counts[token] = counts.get(token, 0) + 1
    return counts


def rank(query, stored_docs):
    """Stored documents ({docId, docName, ocrText, termFrequencies}) that match `query`,
    best first, by TF-IDF cosine similarity."""
    query = query.strip() if isinstance(query, str) else ""
    if not query or not stored_docs:
        return []

    total_documents = len(stored_docs)

    document_frequency = {}
    for doc in stored_docs:
        tfs = doc.get('termFrequencies', {})
        for term in tfs.keys():
            document_frequency[term] = document_frequency.get(term, 0) + 1

    def calculate_idf(term):
        df = document_frequency.get(term, 0)
        if df == 0 or total_documents == 0:
            return 0.0
        # +1: plain log10(N/df) is 0 for a term in every document, so a lone document never matched
        return math.log10(1 + total_documents / df)

    def calculate_tfidf(tf, term):
        return tf * calculate_idf(term)

    # one vector per document by position, not by docId: two documents may share an id
    document_tfidf_vectors = []
    for doc in stored_docs:
        tfs = doc.get('termFrequencies', {})
        doc_vector = {}
        for term, tf in tfs.items():
            doc_vector[term] = calculate_tfidf(tf, term)
        document_tfidf_vectors.append(doc_vector)

    fully_stemmed_query = process_text_pipeline(query)
    if not fully_stemmed_query:
        return []

    query_tf = {}
    for term in fully_stemmed_query:
        query_tf[term] = query_tf.get(term, 0) + 1

    query_vector = {term: calculate_tfidf(tf, term) for term, tf in query_tf.items()}

    scores = []
    for doc, doc_vector in zip(stored_docs, document_tfidf_vectors):
        doc_id = doc.get('docId')
        similarity = calculate_cosine_similarity(query_vector, doc_vector)

        if similarity > 0:
            scores.append({
                "docId": doc_id,
                "docName": doc.get('docName', 'Unknown'),
                "similarity": round(similarity, 4),
                "content": doc.get('ocrText', '')
            })

    scores.sort(key=lambda x: x['similarity'], reverse=True)
    return scores
