import codecs
import os
import pypdf
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
import re
import textwrap

_BLOCK_TAGS = [
    'title', 'body', 'div', 'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hr', 'pre',
    'blockquote', 'section', 'article', 'header', 'footer', 'main', 'nav', 'aside',
    'figure', 'figcaption', 'ul', 'ol', 'li', 'dl', 'dt', 'dd',
    'table', 'caption', 'tr', 'th', 'td',
]

def parse_text(file_path):
    """
    Parses the input file based on its extension and returns the text content.
    """
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    if ext == '.txt':
        return _read_txt(file_path)
    elif ext == '.pdf':
        return _read_pdf(file_path)
    elif ext == '.epub':
        return _read_epub(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

def _read_txt(file_path):
    # Notepad and PowerShell 5's ">" can write UTF-16; both mark it with a BOM
    with open(file_path, 'rb') as f:
        is_utf16 = f.read(2) in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
    # utf-8-sig also reads plain UTF-8, and drops the BOM if there is one
    with open(file_path, 'r', encoding='utf-16' if is_utf16 else 'utf-8-sig') as f:
        return f.read()

def _read_pdf(file_path):
    text = []
    with open(file_path, 'rb') as f:
        reader = pypdf.PdfReader(f)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text.append(content)
    return "\n".join(text)

def _read_epub(file_path):
    book = epub.read_epub(file_path)
    text = []
    # The spine is the reading order; the manifest (get_items) can be in any order
    items = [book.get_item_with_id(item_id) for item_id, _ in book.spine]
    for item in items or book.get_items():
        if item is not None and item.get_type() == ebooklib.ITEM_DOCUMENT:
            # Extract HTML content
            soup = BeautifulSoup(item.get_content(), 'html.parser')
            # Break the text at block tags only: inline tags can sit inside a word or sentence
            for br in soup.find_all('br'):
                br.insert_before('\n')
            for tag in soup.find_all(_BLOCK_TAGS):
                tag.insert_before('\n\n')
                tag.insert_after('\n\n')
            content = soup.get_text()
            text.append(content)
    return "\n".join(text)

# A sentence ends at . ! ? or an ellipsis, plus any closing quotes, before whitespace
_SENTENCE = re.compile(r'.+?(?:[.!?\u2026]+["\'\u201d\u2019)\]]*(?=\s|$)|$)', re.S)
# "Mr." or an initial is not the end of a sentence
_ABBREVIATION = re.compile(r'\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|[A-Z])\.$')

def _split_sentences(text):
    sentences = []
    for sentence in _SENTENCE.findall(text):
        if sentences and _ABBREVIATION.search(sentences[-1]):
            sentences[-1] += sentence
        else:
            sentences.append(sentence)
    return sentences

def _split_paragraph(para, max_chars):
    """
    Splits a paragraph into pieces of at most max_chars: whole if it fits, else by
    sentence, else (for one very long sentence) by line and then by word.
    """
    whole = " ".join(para.split())
    if len(whole) <= max_chars:
        return [whole] if whole else []

    pieces = []
    for sentence in _split_sentences(para):
        flat = " ".join(sentence.split())
        if len(flat) <= max_chars:
            pieces.append(flat)
        else:
            for line in sentence.split('\n'):
                pieces.extend(textwrap.wrap(line, max_chars, break_on_hyphens=False))
    return [piece for piece in pieces if piece]

def chunk_text(text, max_chars=400):
    """
    Splits text into chunks of at most max_chars characters.
    Using a simple regex split for sentences/paragraphs to avoid breaking mid-sentence.
    """
    # A more robust approach might use NLTK or spacy, but keeping dependencies low
    chunks = []
    current_chunk = ""

    # Paragraphs are separated by blank lines; a single newline may just be line wrapping
    for para in re.split(r'\n\s*\n', text):
        for piece in _split_paragraph(para, max_chars):
            # VibeVoice/F5-TTS sweet spot is generally 300-500 chars
            if current_chunk and len(current_chunk) + 1 + len(piece) > max_chars:
                chunks.append(current_chunk)
                current_chunk = piece
            elif current_chunk:
                current_chunk += " " + piece # Use space instead of newline for VibeVoice cleaner joining
            else:
                current_chunk = piece

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
