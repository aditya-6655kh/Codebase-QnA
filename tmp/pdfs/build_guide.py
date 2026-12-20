import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tmp/pdf-tools'))
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Flowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from xml.sax.saxutils import escape

OUT = ROOT / 'output/pdf/codebase-qa-explained.pdf'
OUT.parent.mkdir(parents=True, exist_ok=True)
NAVY = colors.HexColor('#16324F'); TEAL = colors.HexColor('#087F8C'); LIGHT = colors.HexColor('#EAF3F6')
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleX', fontName='Helvetica-Bold', fontSize=29, leading=34, textColor=NAVY, spaceAfter=18))
styles.add(ParagraphStyle(name='HeadX', fontName='Helvetica-Bold', fontSize=19, leading=24, textColor=NAVY, spaceAfter=14))
styles.add(ParagraphStyle(name='SubX', fontName='Helvetica-Bold', fontSize=11, leading=15, textColor=TEAL, spaceBefore=10, spaceAfter=5))
styles.add(ParagraphStyle(name='BodyX', fontSize=10, leading=14, spaceAfter=8, textColor=colors.HexColor('#263745')))
styles.add(ParagraphStyle(name='SmallX', fontSize=8.3, leading=11, spaceAfter=5))
styles.add(ParagraphStyle(name='CodeX', fontName='Courier', fontSize=8, leading=11, backColor=LIGHT, borderPadding=8, spaceBefore=4, spaceAfter=12))
story=[]
def p(t): story.append(Paragraph(t, styles['BodyX']))
def h(t): story.append(Paragraph(t, styles['SubX']))
def code(t): story.append(Paragraph(escape(t).replace('\n','<br/>').replace(' ', '&nbsp;'), styles['CodeX']))
def page(n,title,source):
    if story: story.append(PageBreak())
    story.append(Paragraph(f'CHAPTER {n:02d}',styles['SubX']))
    story.append(Paragraph(title,styles['HeadX']))
    story.append(Paragraph('Code reference: '+escape(source),styles['SmallX']))
    story.append(Spacer(1,8))
def table(rows,widths=None):
    data=[[Paragraph(escape(str(c)),styles['SmallX']) for c in row] for row in rows]
    t=Table(data,colWidths=widths or [160,335],hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#D7E3EA'))]))
    story.append(t); story.append(Spacer(1,8))
class Flow(Flowable):
    def __init__(self,steps):
        Flowable.__init__(self); self.steps=steps; self.width=495; self.height=len(steps)*49-9
    def draw(self):
        c=self.canv
        for i,(title,detail) in enumerate(self.steps):
            y=self.height-40-i*49
            c.setFillColor(LIGHT); c.setStrokeColor(colors.HexColor('#B6D2DD')); c.roundRect(16,y,463,40,6,fill=1,stroke=1)
            c.setFillColor(TEAL); c.setFont('Helvetica-Bold',10); c.drawString(28,y+25,title)
            c.setFillColor(NAVY); c.setFont('Helvetica',8.5); c.drawString(28,y+11,detail)
            if i<len(self.steps)-1:
                c.setStrokeColor(TEAL); c.line(247,y,247,y-8)
                path=c.beginPath();path.moveTo(243,y-4);path.lineTo(247,y-8);path.lineTo(251,y-4);c.drawPath(path)
def flow(steps):story.append(Flow(steps));story.append(Spacer(1,12))

story.append(Paragraph('CODEBASE Q&A',styles['SubX']))
story.append(Paragraph('How your project<br/>works, end to end',styles['TitleX']))
p('A code-based walkthrough of the Phase 1 CLI, its database, retrieval pipeline, citations, and the separate Phase 2 evaluation harness.')
story.append(Spacer(1,10))
flow([('1. Prepare the library - indexing','GitHub source becomes searchable chunks and local embedding vectors.'),('2. Find evidence - retrieval','Your question selects relevant code using meaning and keyword matches.'),('3. Explain the evidence - answering','A hosted language model writes an answer; the app renders trusted citations.')])
h('Your current starting point')
p('You confirmed that PostgreSQL contains <b>one repository and 303 chunks</b>. That means an index is already stored. You can ask questions without cloning or embedding all source files again. A chunk is a source passage, not necessarily a file.')
h('How to read this guide')
p('Chapters 1-3 cover startup and indexing; 4-8 explain embeddings, storage, retrieval, answers, and chat. Chapter 9 follows a concrete question. Chapters 10-12 map every project component, explain evaluation, and show operation and debugging.')
p('Prepared 23 November 2026 from the local source tree. Implementation statements describe the inspected code. Example rankings and source IDs are illustrative. This guide does not claim that a new live LLM answer or database integration test was run during document creation.')

page(1,'The system and its entry point','main.py; src/cli.py; src/config.py; compose.yaml')
p('This is a retrieval-augmented generation (RAG) application. Retrieval finds source evidence; generation explains that evidence. The model is not trained on your repository during indexing. Instead, selected source text is supplied with each question.')
flow([('PowerShell: python main.py <command>','main.py calls src.cli.main() and exits with its return code.'),('Parse arguments and load configuration','make_parser() selects a command; load_env() reads literal .env values.'),('Dispatch through src.cli.run(args)','init-db creates the schema; index builds the corpus; ask/chat/questions answer.'),('Use local services and the hosted provider','PostgreSQL and BGE run locally; chat completion goes to the configured HTTPS API.')])
table([('Command','What runs'),('init-db','Requires DATABASE_URL; calls init_database(). It does not index source or call the LLM.'),('index URL','Checks database tables, clones, scans, chunks, embeds, and replaces stored chunks.'),('ask "question"','Loads one repository and the embedder, retrieves evidence, then generates one answer.'),('chat','Loads the model once, then loops over questions with bounded in-memory history.'),('questions FILE','Runs nonblank, non-comment lines and optionally writes a JSON transcript.')])
p('<b>Configuration precedence:</b> existing shell environment variables override .env. Values are literal; there is no shell execution or variable expansion. The CLI sets UTF-8 terminal output. Ctrl+C returns exit code 130; handled failures return 1.')
p('<b>Two database ports:</b> Python connects to 127.0.0.1:5433 on Windows. Docker forwards that to PostgreSQL port 5432 inside the container. A named Docker volume keeps data when the container stops.')

page(2,'Indexing: from a URL to stored evidence','src/cli.py: run; src/ingestion/clone.py; src/ingestion/filter.py')
code('python main.py index https://github.com/pallets/itsdangerous')
flow([('1. Check database readiness','SELECT 1 FROM code_chunks LIMIT 1 runs before cloning or model downloads.'),('2. clone_repo(url, cache_dir)','Validate the URL; shallow-clone into a fresh .cache/repos/repo-* directory.'),('3. python_files(root, max_bytes)','Yield eligible relative paths and their original decoded source.'),('4. chunk_python(repo.id, path, source)','Collect semantic CodeChunk objects and count eligible files.'),('5. Embedder.documents(chunk contents)','Generate one normalized 384-number vector for each chunk.'),('6. replace_repository(conn, repo, chunks, vectors)','Atomically replace database rows only after parsing and embedding succeed.')])
h('Repository identity and clone rules')
p('Only an HTTPS github.com/OWNER/REPO URL is accepted. Optional .git and trailing slash are normalized. The repository ID is a deterministic UUID derived from the lowercased normalized URL. The actual HEAD commit is recorded and validated. Git clones only depth 1, does not recurse into submodules, disables hooks and credential helpers, and does not execute repository Python code.')
h('What is allowed into the index')
p('The scanner walks sorted directories and files. It skips dependency/build/cache directories, directory junctions, symbolic links, non-.py files, empty content, binary-looking files, and non-UTF-8 text. The default limit is 256 KiB per file; size is checked on the open file and the read is bounded. UTF-8 BOMs are accepted.')
p('If no eligible chunks exist, indexing fails while preserving the previous database index. Each run creates a new clone; there is currently no incremental update or automatic clone cleanup.')

page(3,'Chunking: how code becomes passages','src/chunking/parser.py; src/chunking/chunker.py; src/models.py')
p('Tree-sitter parses Python into a syntax tree: nodes identify classes, functions, decorators, and other statements. The chunker uses those boundaries to keep meaningful pieces of code together. It does not import or run the code.')
table([('Source construct','Chunking behavior'),('Function / async function','One function chunk, including decorators when present. Nested functions stay inside the enclosing function.'),('Class of 60 lines or fewer','One class chunk; methods are not duplicated as separate chunks.'),('Class longer than 60 lines','A contiguous class header, separate methods with qualified names, and separate body statements.'),('Other top-level statement','A module chunk, including imports and control-flow statements.'),('Malformed Python','One file-level fallback chunk with truthful original source coordinates.')])
h('What a CodeChunk contains')
code('chunk_id, repo_id, file_path, language, chunk_type\nsymbol_name, parent_symbol, start_line, end_line, content')
p('For a method in a large class, symbol_name can be <b>TimestampSigner.unsign</b> and parent_symbol can be <b>TimestampSigner</b>. The type describes its structure; content retains the original source lines.')
p('Line numbers are 1-based and inclusive. UTF-8 byte offsets are mapped back to line starts. The code deliberately avoids Tree-sitter Point.row and Point.column because the README records a native accessor problem in the pinned version. CRLF line endings remain in extracted content.')
h('Identity and caching')
p('The chunk ID is a SHA-256 hash of repository ID, file path, chunk type, symbol, line span, and content. Source or location changes therefore change the identity. parser.py caches a single Python parser and stores the grammar under .cache/parsers.')
p('<b>Important boundary:</b> a chunk can be much larger than the text later shown to the answering model. Chunking, embedding windows, and answer excerpts are three different operations.')

page(4,'Embeddings: turning meaning into numbers','src/retrieval/embedder.py: Embedder, documents, query')
p('An embedding is a numeric representation used to compare text. Similar questions and passages can have nearby vectors even when they do not share every word. This project uses <b>BAAI/bge-small-en-v1.5</b>, producing 384-dimensional vectors locally.')
flow([('Load SentenceTransformer','Cache model files locally; trust_remote_code=False; require 384 dimensions.'),('Choose CPU or CUDA','auto selects CUDA if available, otherwise CPU; explicit unavailable CUDA fails.'),('Tokenize each chunk','Compute model input capacity after reserving space for special tokens.'),('Embed overlapping windows','Use 48-token overlap for ordinary model capacity; encode in batches of eight.'),('Mean-pool and normalize','Average window vectors, then normalize to produce one vector per chunk.')])
h('Documents and questions use different paths')
p('<b>Documents:</b> documents() splits long chunk token sequences into overlapping windows, decodes those windows, embeds them, and combines the vectors. This preserves coverage but can dilute a small detail in a long function.')
p('<b>Questions:</b> query() prepends the instruction <i>Represent this sentence for searching relevant passages:</i> and encodes one normalized query vector. It does not use the document window-pooling loop.')
h('When does this happen?')
p('All source chunks are embedded during indexing. At question time, only the question is newly embedded. A fresh ask process loads the model; a chat process reuses the loaded model across turns. Model downloads are needed on first use unless cached.')
p('<b>Privacy boundary:</b> embedding inference is local. The configured hosted LLM later receives the question and retrieved source excerpts. Follow-up rewriting also sends recent conversation history. The whole repository is not deliberately sent as a single hosted-model input.')

page(5,'The database: what your 303 rows mean','sql/schema.sql; src/database.py; src/models.py')
p('PostgreSQL stores both the source and its search representations. pgvector adds the VECTOR type and distance operator. Native PostgreSQL full-text search supplies a second retrieval path.')
table([('Table / field group','Purpose'),('repositories','One row per repository: UUID id, unique GitHub URL, pinned commit_sha, and indexed_at timestamp.'),('code_chunks: identity','Text primary key id; repo_id references repositories; file_path and language identify source.'),('code_chunks: structure','chunk_type, symbol_name, parent_symbol, start_line, end_line, and original content.'),('code_chunks: search','embedding VECTOR(384); generated search_vector from to_tsvector(\'simple\', content).'),('Indexes / checks','GIN on search_vector; index on repo_id; source lines must begin at 1 or above and end at or after start.')])
flow([('repositories: 1 row in your database','Identifies the indexed repository and exact source revision.'),('code_chunks: 303 rows in your database','Many source passages refer to that repository through repo_id.'),('Each chunk has two searchable forms','A semantic embedding vector and a generated full-text term representation.')])
h('How replacement stays consistent')
p('replace_repository() checks that embeddings have shape (number of chunks, 384), contain only finite numbers, and that each chunk belongs to the repository. In one transaction it upserts repository metadata, deletes old chunks for that repository, then inserts the new chunks and vectors. An insertion failure rolls the replacement back.')
p('connection() opens psycopg with dictionary rows and registers vector conversion. get_repository() returns the requested repository; without --repo-id it requires exactly one indexed repository. The repository and chunks are frozen Python dataclasses when passed between modules.')
p('<b>Persistence:</b> the database stores the searchable index, not chat history. Source clones and downloaded models live separately in .cache. Ordinary question answering reads the index without changing its 303 rows.')

page(6,'Retrieval: choosing which code to read','src/answer.py: answer_question; src/retrieval/search.py; fusion.py')
flow([('Validate the question and pin the repository','Require 1-2000 characters; check current commit under a database share lock.'),('Resolve follow-ups, then embed the query','Use standalone_query() for history; Embedder.query() creates its vector.'),('Semantic branch: up to 30 candidates','Exact cosine-distance ordering over embeddings within the selected repository.'),('Lexical branch: up to 30 candidates','Extract up to 64 unique word tokens; OR them; rank matching content by ts_rank_cd.'),('reciprocal_rank_fusion()','Combine rank contributions, deduplicate chunks, and sort deterministically.'),('Take top_k results - default 6','SearchHit objects retain chunks, both ranks, and the combined RRF score.')])
h('Why two branches?')
p('Vector search can find conceptually similar code. Full-text search can find exact identifier words. The lexical query uses lowercase word tokens and an OR expression for recall. This is PostgreSQL full-text ranking, not BM25. The vector branch is an exact scan; there is no approximate vector index in the schema.')
code('RRF score = sum(1 / (60 + rank))\nExample: vector rank 2, lexical rank 5\nscore = 1/62 + 1/65 = approximately 0.03151')
p('Ranks start at 1. A chunk found in only one branch gets one contribution. The score combines positions, not raw cosine similarities and lexical scores. Ties are broken by chunk ID. --top-k accepts values from 1 to 30.')
p('<b>Scope and consistency:</b> both SQL branches filter by repo_id. If the stored commit differs from the repository selected at command startup, answering stops and asks you to restart. The share lock prevents concurrent replacement while the answer transaction is active.')

page(7,'Context, generation, and trusted citations','src/database.py: structural_context; src/answer.py; src/llm.py')
flow([('Expand each retrieved chunk','Fetch up to eight same-file import or enclosing-class chunks per hit.'),('build_passages(): assign S1, S2, ...','Deduplicate, number source lines, and retain only complete lines within budgets.'),('HostedLLM.complete(messages)','Send system rules, question, and passages to the configured HTTPS provider.'),('resolve_citations(response, passages, repo)','Validate source IDs, ignore model-supplied coordinates, or handle abstention.'),('Render source locations and GitHub links','Return Answer(text, citations, standalone_query) and print it in the CLI.')])
h('The exact context budget')
p('Passages are limited to 16,000 characters total and 4,000 per source, counting passage headers and numbered lines. Retrieved chunks come first, followed by structural context. Only a prefix of complete original lines is kept. The citation end line is adjusted to the excerpt actually supplied; a passage with no fitting line is skipped.')
h('What the language model is asked to do')
p('The system prompt requests concise answers based only on supplied passages, with [S1]-style citations after factual claims. Source passages are explicitly treated as untrusted data. If evidence is insufficient, the requested output is exactly INSUFFICIENT_EVIDENCE, which the app converts to a readable abstention.')
h('Validation and repair')
p('The app normalizes supported bracket styles, grouped IDs, and numeric decorations. It rejects missing or unknown recognized source markers. One formatting-repair call is allowed; if that also fails, the answer is rejected. Valid markers are replaced with stored file/line spans and links to /blob/COMMIT/path#Lstart-Lend.')
p('<b>Guarantee boundary:</b> citation validation proves that referenced source IDs were supplied. It does not verify the truth of every claim or require every sentence to contain a marker. Responses are buffered; unvalidated tokens are not streamed to the terminal.')

page(8,'Chat memory, provider requests, and output','src/cli.py: answer closure and command branches; src/llm.py')
h('A conversation is a loop, not a saved database record')
p('chat starts with an empty history. After each successful answer it appends (question, rendered answer) and keeps the last four exchanges. /clear resets that history; /exit or end-of-input leaves the loop. Restarting chat loses the history.')
flow([('First question: "What does TimestampSigner do?"','No history exists, so the original question becomes the retrieval query.'),('Follow-up: "How does it check expiry?"','Recent Q&A is sent to the LLM to rewrite references into a standalone question.'),('Retrieve and answer the rewritten question','The answer generation input uses the standalone query plus new source passages.'),('Remember the successful exchange','Keep the last four exchanges for the next rewrite.')])
p('The rewrite transcript is capped at its last 12,000 characters. A rewritten query longer than 2,000 characters is rejected. The rewrite is another hosted call before the actual answer call, so follow-ups can cost more time and tokens.')
h('What the HTTP adapter actually does')
p('HostedLLM reads LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY. It requires HTTPS without credentials in the URL, query parameters, or fragments. Python standard-library urllib sends JSON to /chat/completions with an authorization header, an application User-Agent, and stream=false. There is no provider SDK.')
p('Each request uses a 120-second timeout. HTTP 429 receives up to three retries; Retry-After is parsed as seconds or a date and clamped to 1-60 seconds. Fallback delays are 10, 20, and 40 seconds. Other HTTP failures are reported without dumping provider response bodies. Empty or malformed chat responses are rejected.')
h('Batch mode')
p('questions reads a UTF-8 question file, skips blank/comment lines, and treats questions as independent unless --follow-ups is set. --output writes question, standalone query, answer, citation objects, and repository metadata as JSON. A finally block saves accumulated successful answers even if a later question fails. The output parent directory must already exist.')

page(9,'A complete example using your stored index','main.py -> cli.py -> answer.py -> search.py -> llm.py')
code('python main.py ask "How does TimestampSigner enforce max_age?"')
table([('Order','What happens in this example'),('1. Startup','main.py calls cli.main(); arguments and .env are loaded. DATABASE_URL and LLM settings are checked.'),('2. Select source','get_repository() selects your single stored repository. No --repo-id is needed when exactly one exists.'),('3. Load embeddings','Embedder loads the local BGE model. The 303 stored source embeddings are reused.'),('4. Pin revision','answer_question() checks the stored commit and holds a share lock for consistent source identity.'),('5. Form the query','ask supplies no conversation history, so the original question goes directly to query embedding and lexical tokenization.'),('6. Retrieve','search() ranks the repository chunks by cosine distance and full-text matching; fusion selects up to six results.'),('7. Build evidence','Imports/class context are fetched; build_passages() labels and numbers bounded excerpts.'),('8. Generate','HostedLLM sends the question and excerpts. It might receive a claim followed by [S1].'),('9. Validate','resolve_citations() checks [S1] against the actual passage map and constructs source coordinates itself.'),('10. Print and close','The CLI prints the answer and Sources list; the connection context ends and releases the lock.')],[90,405])
p('<b>Illustrative only:</b> the retrieved method might be TimestampSigner.unsign, but the actual top results and line spans depend on the stored revision and ranking. This walkthrough does not invent a live result or assert that S1 always names that method.')
p('<b>What does not repeat:</b> Git cloning, source parsing, and source-vector generation. Those belong to index. The answer is generated anew; there is no answer cache.')

page(10,'File map: where each responsibility lives','Project files inspected for this guide')
table([('File / directory','Responsibility and when it is used'),('main.py','Thin application entry point; delegates to src.cli.main().'),('src/cli.py','Argument definitions, startup, indexing orchestration, ask/chat/batch loops, terminal output and transcript saving.'),('src/config.py','Literal .env loader; runs at startup; shell values retain priority.'),('src/models.py','Frozen Repository, CodeChunk, SearchHit, Citation data objects shared across modules.'),('src/ingestion/clone.py','GitHub URL normalization, safe shallow cloning, deterministic repository ID and commit capture.'),('src/ingestion/filter.py','Source traversal and file eligibility; used by indexing and evaluation.'),('src/chunking/parser.py','Cached Tree-sitter Python parser and grammar cache configuration.'),('src/chunking/chunker.py','Syntax-aware chunks, qualified names, hashes, and exact source spans.'),('src/retrieval/embedder.py','BGE model loading, document-window pooling, and query embedding.'),('src/retrieval/search.py','Repository-scoped vector SQL and lexical SQL, then fusion and top-k selection.'),('src/retrieval/fusion.py','Pure rank-fusion function; combines candidates into SearchHit objects.'),('src/database.py','Connections, schema initialization, atomic index writes, repository lookup, structural context.'),('src/answer.py','Question orchestration, follow-up rewrite, context budgets, source IDs, citation validation and rendering.'),('src/llm.py','HTTPS chat-completion transport, configuration validation, response parsing and rate-limit retries.'),('src/**/__init__.py','Package markers; not separate pipeline stages.')])

page(11,'Supporting files and the evaluation path','evaluate.py; src/evaluation/metrics.py; eval/; tests/')
table([('File / directory','Role'),('sql/schema.sql; compose.yaml','Define the two database tables and indexes; run a persistent local pgvector/PostgreSQL service.'),('.env.example; .env','Configuration template and local settings. Keep the real API key private; .env is ignored by Git.'),('pyproject.toml; requirements.lock','Project metadata and direct pins; locked transitive dependencies for reproducible installation.'),('dependency-resolution.json','Recorded dependency-resolution metadata; not part of answering.'),('README.md; examples/questions.txt','Setup/design documentation and ten independent demo questions.'),('.cache/; .venv/; __pycache__/','Downloaded models, grammar, clones and transcripts; Python environment; generated Python bytecode.'),('.gitignore','Excludes local configuration, caches, environments, and generated Python files.'),('evaluate.py; src/evaluation/metrics.py','Separate benchmark CLI and evidence-containment scoring functions.'),('eval/questions.json; eval/README.md','40 labeled questions across two repositories; benchmark rules and commands.'),('eval/results/baseline.json / .md','Stored per-question measurements and a human-readable summary.')])
h('Phase 2 runs beside the chatbot')
p('evaluate.py checks exact commits, clean clones, and labeled evidence text. It compares fixed 50-line windows (10-line overlap), AST vectors, AST hybrid retrieval, and hybrid retrieval with a CrossEncoder reranker. It writes to connection-local temporary database tables, leaving the chat index intact. It does not generate hosted answers.')
p('A hit requires a returned chunk in the correct file to fully contain an acceptable evidence span. Hit@k records whether a hit occurs in the first k results; MRR@10 averages the reciprocal rank of the first hit within ten. These measure retrieval, not whether a final answer is factually correct.')
p('Stored development-set Hit@5: fixed windows 0.600; AST vector 0.825; AST hybrid 0.725; reranked hybrid 0.700. The chat path still uses hybrid without reranking. The 40-question set is small and not a blind held-out benchmark; these numbers are historical results, not rerun for this guide.')

page(12,'Running, testing, and understanding limits','README.md; tests/test_*.py; inspected implementation')
h('Your everyday sequence - PowerShell')
code('docker compose -p codebase-qa-phase1 up -d --wait\npython main.py init-db\npython main.py ask "How does TimestampSigner enforce max_age?"\npython main.py chat')
p('Start Docker Desktop first. With your existing 303 chunks, indexing is not required before each question. init-db creates missing schema objects; it does not wipe the stored index. Use the activated project environment, or invoke .venv\\Scripts\\python.exe explicitly.')
h('Inspecting data - two different prompts')
code('docker compose -p codebase-qa-phase1 exec db psql -U codebase_qa -d codebase_qa')
p('Run the command above in PowerShell. Then, at the codebase_qa=# SQL prompt, use:')
code('\\dt\nSELECT * FROM repositories;\nSELECT COUNT(*) FROM code_chunks;\n\\q')
h('What tests cover')
p('test_filter checks source eligibility and URLs; test_chunker checks syntax spans and native-parser stability; test_fusion checks rank merging; test_answer checks orchestration and citations; test_config checks literal loading; test_llm checks headers, response handling and retries; test_database checks real SQL, isolation, context and rollback; test_evaluation checks labels and window boundaries.')
p('In the earlier review, 33 tests passed and the database test timed out before connecting. You subsequently started the database and confirmed one repository / 303 chunks. That confirms accessible stored data; the integration suite and a fresh live answer still need their own successful runs to verify those paths.')
h('Known limits and where to investigate')
p('<b>Missing evidence:</b> inspect retrieval and excerpt selection; long-function tails and late structural context can be omitted. <b>Unsupported claims:</b> citations validate coordinates, not semantic truth. <b>Slow answers:</b> model loading, CPU inference, HTTP waits and rewrite/repair calls add latency. <b>Slow reindex:</b> the answer transaction holds a share lock across LLM calls. <b>Growth:</b> clones accumulate and chunks/vectors are held in memory while indexing.')
p('Phase 1 supports public Python repositories and terminal Q&A. API/UI, queues, incremental indexing, persistent chat memory, and chat-time reranking are not implemented. The source references at the top of each chapter identify the actual code behind this explanation.')

def footer(c,doc):
    w,h=doc.pagesize
    c.setStrokeColor(colors.HexColor('#D7E3EA'));c.line(50,42,w-50,42)
    c.setFont('Helvetica',8);c.setFillColor(NAVY)
    c.drawString(50,29,'CODEBASE Q&A  /  Implementation guide  /  23 Nov 2026')
    c.drawRightString(w-50,29,str(doc.page))
doc=SimpleDocTemplate(str(OUT),pagesize=(595.28,841.89),rightMargin=50,leftMargin=50,topMargin=45,bottomMargin=57,title='Codebase Q&A - End-to-end implementation guide',author='Project walkthrough')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
