"""The approaches offered per file type."""
from ..registry import register_approach
from ..specs import ApproachSpec, ModelRole, OptionSpec

EMBEDDING = ModelRole('embedding', 'Embedding model', ('embedding',), help='Embeds chunks and queries.')
RERANKER = ModelRole('reranker', 'Reranker model (optional)', ('reranker',), required=False,
                     help='Reorders retrieved results. Leave empty to skip reranking.')
STT = ModelRole('stt', 'Speech-to-text model', ('stt',))
DIARIZATION = ModelRole('diarization', 'Speaker diarization model', ('diarization',))
VLM = ModelRole('vlm', 'Vision-language model', ('vlm',))

TEXT_RETRIEVAL = ('similarity', 'mmr', 'hybrid')
TEXT_CHUNKERS = ('fixed', 'overlapping', 'semantic', 'hierarchical')
LANGUAGE = OptionSpec('language', 'Spoken language', 'string', default='auto',
                      help='Language code such as "en", or "auto" to detect.')
SPEAKERS = (
    OptionSpec('min_speakers', 'Minimum speakers', 'int', default=1, min=1, max=50),
    OptionSpec('max_speakers', 'Maximum speakers', 'int', default=5, min=1, max=50),
)

# --- PDF / documents / text / other --------------------------------------------------------
register_approach(ApproachSpec(
    id='colpali', name='ColPali (page-level visual retrieval)', category='visual',
    description='Treats each page as an image and retrieves pages directly. No parsing, chunking or text embedding.',
    file_types=('pdf', 'image'),
    model_roles=(ModelRole('colpali', 'ColPali model', ('colpali',)),
                 ModelRole('vlm', 'Vision-language model (answers from pages)', ('vlm',),
                           help='Reads the retrieved page images to write the answer.')),
    options=(
        OptionSpec('page_dpi', 'Page render DPI', 'int', default=144, min=72, max=300, file_types=('pdf', 'docx')),
        OptionSpec('top_k_pages', 'Pages to retrieve', 'int', default=8, min=1, max=20),
        OptionSpec('min_score', 'Minimum relevance', 'float', default=0.7, min=0.0, max=2.0,
                   help='A page must score at least this per word of the question (ColPali MaxSim divided by the number '
                        'of query tokens). On real data relevant pages score about 0.8-1.1 and unrelated ones 0.5-0.7. '
                        '0 keeps every page.'),
    ),
    uses_parsing=False, uses_embedding_config=False,
    note='Works on scanned PDFs and images too. PDFs are limited to 150 pages.',
    implemented=True,
))

register_approach(ApproachSpec(
    id='basic_parsing', name='Basic parsing (document loaders)', category='basic_parsing',
    description='Extracts text with standard document-loader libraries.',
    file_types=('pdf', 'docx', 'text', 'other'),
    model_roles=(EMBEDDING, RERANKER),
    options=(
        OptionSpec('loader', 'Loader', 'choice', default='pypdf', file_types=('pdf',),
                   choices=(('pypdf', 'PyPDF'),)),
        OptionSpec('loader', 'Loader', 'choice', default='python_docx', file_types=('docx',),
                   choices=(('python_docx', 'python-docx'),)),
        OptionSpec('loader', 'Loader', 'choice', default='builtin', file_types=('other',),
                   choices=(('builtin', 'Built-in (Markdown, HTML, JSON, XML)'),)),
        OptionSpec('loader', 'Loader', 'choice', default='text', file_types=('text',),
                   choices=(('text', 'Plain text'),)),
    ),
    chunkers=TEXT_CHUNKERS, retrieval_strategies=TEXT_RETRIEVAL,
    implemented=True,
))

register_approach(ApproachSpec(
    id='advanced_docling', name='Advanced parsing: Docling', category='advanced_parsing',
    description='Document AI that keeps layout, tables and reading order.',
    file_types=('pdf', 'docx', 'other'),
    model_roles=(EMBEDDING, RERANKER),
    options=(
        OptionSpec('ocr', 'Run OCR on scanned pages', 'bool', default=True),
        OptionSpec('table_structure', 'Extract table structure', 'bool', default=True),
    ),
    chunkers=TEXT_CHUNKERS, retrieval_strategies=TEXT_RETRIEVAL,
))

register_approach(ApproachSpec(
    id='advanced_mineru', name='Advanced parsing: MinerU', category='advanced_parsing',
    description='Document AI strong on complex layouts, formulas and tables. Sections follow the headings it finds.',
    file_types=('pdf', 'docx'),
    model_roles=(ModelRole('mineru', 'MinerU parsing service', ('mineru',)), EMBEDDING, RERANKER),
    options=(
        OptionSpec('backend', 'Backend', 'choice', default='pipeline', choices=(
            ('pipeline', 'pipeline: general, many languages'),
            ('hybrid-auto-engine', 'hybrid-auto-engine: high accuracy, many languages'),
            ('vlm-auto-engine', 'vlm-auto-engine: high accuracy, Chinese and English only'),
        )),
        OptionSpec('lang', 'Document language', 'choice', default='en', choices=(
            ('en', 'English'), ('ch', 'Chinese / English'), ('ch_lite', 'Chinese / English / Japanese'),
            ('korean', 'Korean'), ('japan', 'Japanese'), ('latin', 'Latin-script languages'), ('arabic', 'Arabic'),
            ('east_slavic', 'Russian / Ukrainian / Belarusian'), ('cyrillic', 'Cyrillic languages'),
            ('devanagari', 'Hindi / Devanagari'), ('ta', 'Tamil'), ('te', 'Telugu'), ('ka', 'Kannada'),
            ('th', 'Thai'), ('el', 'Greek'),
        ), help='Improves OCR accuracy (pipeline and hybrid backends).'),
        OptionSpec('parse_method', 'Parse method', 'choice', default='auto', choices=(
            ('auto', 'Auto'), ('txt', 'Text layer'), ('ocr', 'OCR (scanned documents)'),
        ), help='Pipeline and hybrid backends only.'),
        OptionSpec('formula_enable', 'Recognise formulas', 'bool', default=True),
        OptionSpec('table_enable', 'Recognise tables', 'bool', default=True),
    ),
    chunkers=TEXT_CHUNKERS, retrieval_strategies=TEXT_RETRIEVAL,
    implemented=True,
))

# --- Excel / CSV ----------------------------------------------------------------------------
TABULAR_CHUNKERS = ('row_based', 'fixed', 'semantic')
HEADER_ROW = OptionSpec('header_row', 'Header row number', 'int', default=1, min=1, max=100,
                        help='1 = first row holds the column names.')

register_approach(ApproachSpec(
    id='tabular_basic', name='Basic parsing (data loaders)', category='basic_parsing',
    description='Loads Excel and CSV files with standard data loaders.',
    file_types=('spreadsheet',),
    model_roles=(EMBEDDING, RERANKER),
    options=(
        HEADER_ROW,
        OptionSpec('sheet', 'Sheet name (Excel)', 'string', help='Leave empty to read all sheets.'),
        OptionSpec('delimiter', 'CSV delimiter', 'string', default=',', help='One character.'),
    ),
    chunkers=TABULAR_CHUNKERS, retrieval_strategies=TEXT_RETRIEVAL,
    implemented=True,
))

register_approach(ApproachSpec(
    id='tabular_structured', name='Advanced parsing: table-aware', category='advanced_parsing',
    description='Keeps headers, columns, rows and relationships intact before indexing.',
    file_types=('spreadsheet',),
    model_roles=(EMBEDDING, RERANKER),
    options=(
        HEADER_ROW,
        OptionSpec('row_format', 'Row text format', 'choice', default='key_value',
                   choices=(('key_value', 'column: value'), ('markdown', 'Markdown table'), ('json', 'JSON'))),
        OptionSpec('describe_columns', 'Add column descriptions', 'bool', default=False),
    ),
    chunkers=TABULAR_CHUNKERS, retrieval_strategies=TEXT_RETRIEVAL,
    implemented=True,
))

# --- Image ----------------------------------------------------------------------------------
register_approach(ApproachSpec(
    id='clip', name='CLIP', category='visual',
    description='Embeds images and text in one space so text queries find matching images.',
    file_types=('image',),
    model_roles=(ModelRole('clip', 'CLIP model', ('clip',)),
                 ModelRole('vlm', 'Vision-language model (optional, answers from images)', ('vlm',), required=False)),
    options=(OptionSpec('top_k', 'Images to retrieve', 'int', default=5, min=1, max=50),),
    uses_parsing=False, uses_embedding_config=False,
))

register_approach(ApproachSpec(
    id='vlm_caption', name='VLM-based processing', category='vlm',
    description='A vision-language model describes each image; the description is embedded as text.',
    file_types=('image',),
    model_roles=(VLM, EMBEDDING, RERANKER),
    options=(
        OptionSpec('prompt', 'Description prompt', 'text', default='Describe this image in detail, including any text.'),
    ),
    retrieval_strategies=TEXT_RETRIEVAL,
    implemented=True,
    default_score_threshold=0.3,  # short questions score low against long transcripts / descriptions
))

# --- Audio ----------------------------------------------------------------------------------
AUDIO_CHUNKERS = ('time_based', 'fixed', 'semantic')

SEGMENT_SECONDS = OptionSpec('segment_seconds', 'Transcription window (seconds)', 'int', default=20, min=5, max=60,
                             help='The audio is cut into windows of this length before transcription; chunks keep their time range.')

register_approach(ApproachSpec(
    id='audio_stt', name='Speech-to-text', category='audio',
    description='Transcribes the audio, then chunks and embeds the transcript. Sources show the time range.',
    file_types=('audio',),
    model_roles=(STT, EMBEDDING, RERANKER),
    options=(LANGUAGE, SEGMENT_SECONDS),
    chunkers=AUDIO_CHUNKERS, retrieval_strategies=TEXT_RETRIEVAL,
    implemented=True,
    default_score_threshold=0.3,  # short questions score low against long transcripts / descriptions
))

register_approach(ApproachSpec(
    id='audio_stt_diarization', name='Speech-to-text + speaker diarization', category='audio',
    description='Transcribes the audio and labels who spoke, so answers can cite speakers.',
    file_types=('audio',),
    model_roles=(STT, DIARIZATION, EMBEDDING, RERANKER),
    options=(LANGUAGE, *SPEAKERS),
    chunkers=('speaker_turn', 'time_based', 'fixed'), retrieval_strategies=TEXT_RETRIEVAL,
    default_score_threshold=0.3,  # short questions score low against long transcripts / descriptions
))

# --- Video ----------------------------------------------------------------------------------
register_approach(ApproachSpec(
    id='video_multimodal', name='Multimodal video RAG', category='video',
    description=('Uses both speech and visual frames: transcript text and frame images are embedded and stored, '
                 'and a vision-language model writes the final answer.'),
    file_types=('video',),
    model_roles=(STT, EMBEDDING,
                 ModelRole('multimodal_embedding', 'Image / multimodal embedding model', ('clip',),
                           help='Embeds extracted frames.'),
                 VLM, RERANKER),
    options=(
        LANGUAGE,
        OptionSpec('frame_interval_seconds', 'Extract a frame every (seconds)', 'float', default=5.0, min=0.5, max=120),
        OptionSpec('max_frames', 'Maximum frames per video', 'int', default=200, min=1, max=5000),
    ),
    chunkers=('time_based',), retrieval_strategies=('similarity', 'mmr'),
    reference_url='https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/notebooks/multimodal-rag/multimodal-rag-llamaindex.ipynb',
    note='Pattern follows the OpenVINO + LlamaIndex multimodal RAG notebook.',
    default_score_threshold=0.3,  # short questions score low against long transcripts / descriptions
))

register_approach(ApproachSpec(
    id='video_stt', name='Speech-to-text + FFmpeg', category='video',
    description=('FFmpeg extracts the audio track, which is transcribed, chunked and embedded. Optionally a vision-language '
                 'model also describes frames, so questions about what is on screen can be answered. Sources show the time range.'),
    file_types=('video',),
    model_roles=(STT, EMBEDDING,
                 ModelRole('vlm', 'Vision-language model (optional: describes frames)', ('vlm',), required=False,
                           help='Select one to answer questions about what is on screen. Without it, turn "Describe what is on screen" off.'),
                 RERANKER),
    options=(
        LANGUAGE, SEGMENT_SECONDS,
        OptionSpec('describe_frames', 'Describe what is on screen', 'bool', default=True,
                   help='A vision-language model describes frames taken at regular intervals; the descriptions are indexed '
                        'next to the transcript. Slower: one model call per frame.'),
        OptionSpec('frame_interval_seconds', 'Take a frame every (seconds)', 'float', default=10.0, min=2.0, max=120.0),
        OptionSpec('max_frames', 'Maximum frames per video', 'int', default=120, min=1, max=1000,
                   help='Longer videos use a wider interval so the whole video is covered.'),
    ),
    chunkers=AUDIO_CHUNKERS, retrieval_strategies=TEXT_RETRIEVAL,
    implemented=True,
    default_score_threshold=0.3,

))

register_approach(ApproachSpec(
    id='video_stt_diarization', name='STT + FFmpeg + speaker diarization', category='video',
    description='FFmpeg extracts the audio, then speech-to-text and speaker diarization are indexed.',
    file_types=('video',),
    model_roles=(STT, DIARIZATION, EMBEDDING, RERANKER),
    options=(
        LANGUAGE, *SPEAKERS,
        OptionSpec('audio_sample_rate', 'Audio sample rate (Hz)', 'choice', default='16000',
                   choices=(('16000', '16000'), ('22050', '22050'), ('44100', '44100'))),
    ),
    chunkers=('speaker_turn', 'time_based', 'fixed'), retrieval_strategies=TEXT_RETRIEVAL,
    default_score_threshold=0.3,  # short questions score low against long transcripts / descriptions
))
