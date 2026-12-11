"""File types, chunkers, retrieval strategies and shared option sets."""
from ..registry import register_chunker, register_file_type, register_retrieval
from ..specs import ChunkerSpec, FileTypeSpec, OptionSpec, RetrievalSpec

# --- File types -----------------------------------------------------------------------------
for _spec in (
    FileTypeSpec('pdf', 'PDF', ('.pdf',)),
    FileTypeSpec('image', 'Image', ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')),
    FileTypeSpec('audio', 'Audio', ('.mp3', '.wav', '.m4a', '.flac', '.ogg')),
    FileTypeSpec('video', 'Video', ('.mp4', '.mkv', '.mov', '.avi', '.webm')),
    FileTypeSpec('docx', 'DOC / DOCX', ('.doc', '.docx')),
    FileTypeSpec('spreadsheet', 'Excel / CSV', ('.xlsx', '.xls', '.csv')),
    FileTypeSpec('text', 'TXT', ('.txt',)),
    FileTypeSpec('other', 'Other formats', ('.md', '.html', '.htm', '.json', '.xml'),
                 'Markdown, HTML, JSON and XML.'),
):
    register_file_type(_spec)

# --- Chunkers -------------------------------------------------------------------------------
CHUNK_SIZE = OptionSpec('chunk_size', 'Chunk size (characters)', 'int', default=1000, min=100, max=20000)
CHUNK_OVERLAP = OptionSpec('chunk_overlap', 'Overlap (characters)', 'int', default=200, min=0, max=5000,
                           help='Must be smaller than the chunk size.')

for _spec in (
    ChunkerSpec('fixed', 'Fixed-size', 'Split into chunks of a fixed length.', (CHUNK_SIZE,)),
    ChunkerSpec('overlapping', 'Overlapping', 'Fixed-size chunks that share text with their neighbours.',
                (CHUNK_SIZE, CHUNK_OVERLAP)),
    ChunkerSpec('semantic', 'Semantic', 'Split where the meaning changes, using the embedding model.', (
        OptionSpec('breakpoint_percentile', 'Breakpoint percentile', 'int', default=95, min=50, max=99,
                   help='Higher = fewer, larger chunks.'),
        OptionSpec('min_chunk_size', 'Minimum chunk size (characters)', 'int', default=200, min=50, max=5000),
    )),
    ChunkerSpec('hierarchical', 'Hierarchical', 'Parent chunks for context, small child chunks for matching.', (
        OptionSpec('parent_chunk_size', 'Parent chunk size', 'int', default=2000, min=200, max=50000),
        OptionSpec('child_chunk_size', 'Child chunk size', 'int', default=400, min=50, max=10000),
    )),
    ChunkerSpec('row_based', 'Row-based', 'One chunk per row or per group of rows, headers kept with each chunk.', (
        OptionSpec('rows_per_chunk', 'Rows per chunk', 'int', default=1, min=1, max=1000),
    )),
    ChunkerSpec('time_based', 'Time-window', 'Group transcript segments into windows of fixed duration.', (
        OptionSpec('window_seconds', 'Window length (seconds)', 'int', default=30, min=5, max=600),
        OptionSpec('overlap_seconds', 'Overlap (seconds)', 'int', default=5, min=0, max=120),
    )),
    ChunkerSpec('speaker_turn', 'Speaker turns', 'One chunk per speaker turn (merges very short turns).', (
        OptionSpec('min_turn_seconds', 'Merge turns shorter than (seconds)', 'int', default=3, min=0, max=60),
    )),
):
    register_chunker(_spec)

# --- Retrieval strategies -------------------------------------------------------------------
TOP_K = OptionSpec('top_k', 'Top K', 'int', default=5, min=1, max=100, help='Results fetched per query.')

# Cosine similarity between the question and a chunk. On real data relevant chunks score about 0.5-0.9 and clearly
# unrelated questions 0.2-0.4, so the default drops the obvious misses. 0 keeps every result.
DEFAULT_SCORE_THRESHOLD = 0.45
SCORE_THRESHOLD = OptionSpec(
    'score_threshold', 'Minimum score', 'float', default=DEFAULT_SCORE_THRESHOLD, min=0.0, max=0.95,
    help='Chunks scoring below this similarity are dropped, even if fewer than Top K remain. '
         '0 keeps every result; raise it to be stricter.')

for _spec in (
    RetrievalSpec('similarity', 'Similarity search', 'Nearest vectors by cosine similarity.', (
        TOP_K,
        SCORE_THRESHOLD,
    )),
    RetrievalSpec('mmr', 'MMR (diverse results)', 'Balances relevance against variety in the results.', (
        TOP_K,
        OptionSpec('fetch_k', 'Candidates to consider', 'int', default=20, min=1, max=500),
        OptionSpec('lambda_mult', 'Relevance vs diversity', 'float', default=0.5, min=0.0, max=1.0,
                   help='1 = pure relevance, 0 = maximum diversity.'),
        SCORE_THRESHOLD,
    )),
    RetrievalSpec('hybrid', 'Hybrid (vector + keyword)', 'Combines dense vectors with keyword (sparse) matching.', (
        TOP_K,
        OptionSpec('dense_weight', 'Vector weight', 'float', default=0.7, min=0.0, max=1.0,
                   help='Keyword weight is 1 minus this value.'),
        SCORE_THRESHOLD,
    )),
):
    register_retrieval(_spec)

# Shared by every approach that can rerank.
RERANKING_OPTIONS = (
    OptionSpec('top_n', 'Keep top N after reranking', 'int', default=5, min=1, max=100),
)
