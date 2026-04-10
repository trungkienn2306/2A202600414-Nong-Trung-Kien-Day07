# Lab 7 — Giải thích logic code, luồng chạy, ví dụ (dễ hiểu)

Tài liệu này giải thích chi tiết 3 file:

- `src/chunking.py`
- `src/store.py`
- `src/agent.py`

Mục tiêu: giúp bạn nắm được **logic cốt lõi**, hiểu các **thuật ngữ**, và biết chương trình chạy theo **luồng nào** từ input đến output.

---

## 1) Thuật ngữ quan trọng (giải thích ngắn, dễ nhớ)

- `Embedding`: biến text thành vector số (danh sách float) để máy tính so sánh nghĩa.
- `Vector similarity`: độ giống nhau giữa 2 vector. Ở bài này dùng tích vô hướng hoặc cosine.
- `Cosine similarity`: đo độ gần về hướng của 2 vector, giá trị thường trong [-1, 1].
- `Chunk`: mảnh nhỏ của văn bản sau khi chia.
- `Chunking`: kỹ thuật chia tài liệu lớn thành nhiều chunk nhỏ.
- `Metadata`: thông tin phụ đi kèm chunk (vd: `source`, `doc_id`, `lang`, `department`).
- `Vector store`: nơi lưu `{content, embedding, metadata}` để truy hồi theo độ giống nghĩa.
- `Top-k retrieval`: lấy k kết quả có điểm tương đồng cao nhất.
- `RAG` (Retrieval-Augmented Generation): lấy ngữ cảnh từ kho tri thức rồi mới yêu cầu LLM trả lời.

---

## 2) Logic trong `src/chunking.py`

File này có 3 kiểu chunking + hàm tính similarity + comparator.

### 2.1 `FixedSizeChunker` (đã có sẵn)

- Chia text theo độ dài cố định `chunk_size`.
- Có `overlap` để hai chunk liên tiếp trùng nhau một đoạn ngắn.
- Dùng tốt khi bạn muốn cách chia đơn giản, dễ kiểm soát kích thước.

Ví dụ nhanh:

- `chunk_size=10`, `overlap=2`
- `"abcdefghijklmnopqrst"` -> `["abcdefghij", "ij..."]` (chunk sau bắt đầu bằng 2 ký tự cuối chunk trước).

### 2.2 `SentenceChunker`

Logic đã làm:

1. `_split_sentences(text)`:
   - Chuẩn hóa `".\n"` thành `". "`.
   - Dùng regex `(?<=[.!?])\s+` để cắt sau dấu kết câu (`.`, `!`, `?`) nếu có khoảng trắng.
2. `chunk(text)`:
   - Lấy danh sách câu.
   - Gom theo nhóm `max_sentences_per_chunk`.
   - Nối lại bằng 1 khoảng trắng, `strip` để sạch khoảng trắng.

Ý nghĩa:

- Chunk có tính ngữ nghĩa tốt hơn chia theo số ký tự.
- Dễ đọc, nhưng kích thước chunk không đều.

### 2.3 `RecursiveChunker`

Đây là chunker “linh hoạt theo cấu trúc”.

`DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]`

Ý tưởng:

- Ưu tiên cắt ở ranh giới “đẹp” (đoạn, dòng, câu, từ).
- Nếu vẫn chưa đủ nhỏ thì cắt cứng (`""` hoặc hết separator).

Luồng `_split(current_text, remaining_separators)`:

1. Nếu đoạn hiện tại `<= chunk_size`: giữ nguyên.
2. Nếu không còn separator: `_hard_split` theo `chunk_size`.
3. Lấy separator đầu tiên:
   - không có trong text -> thử separator tiếp theo.
   - có trong text -> split ra nhiều phần:
     - phần nào ngắn thì giữ
     - phần nào còn dài thì đệ quy với separator còn lại

Sau đó `_merge_splits`:

- Ghép các mảnh nhỏ liền kề nếu ghép lại không vượt `chunk_size`.
- Mục tiêu: giảm quá nhiều chunk vụn.

### 2.4 `compute_similarity(vec_a, vec_b)`

Logic:

- Nếu một vector rỗng hoặc norm bằng 0 -> trả `0.0` (tránh chia 0).
- Công thức:
  - `dot = sum(a_i * b_i)`
  - `norm_a = sqrt(sum(a_i^2))`
  - `norm_b = sqrt(sum(b_i^2))`
  - `cos = dot / (norm_a * norm_b)`

### 2.5 `ChunkingStrategyComparator.compare`

Hàm này chạy cả 3 chiến lược trên cùng 1 text, trả về:

- `count`: số lượng chunk
- `avg_length`: độ dài trung bình chunk
- `chunks`: danh sách chunk

Mục đích: dễ A/B test giữa các strategy.

---

## 3) Logic trong `src/store.py`

`EmbeddingStore` là lớp quan trọng nhất cho retrieval.

### 3.1 Thiết kế 2 chế độ chạy

- Nếu có `chromadb` -> dùng Chroma (persistent-like vector DB API).
- Nếu không có -> fallback sang in-memory list (`self._store`).

Điểm kỹ thuật đã làm:

- Tên collection Chroma được gắn `uuid` để tránh “dính dữ liệu cũ” giữa các lần test.
- Dữ liệu mỗi record chuẩn hóa gồm:
  - `id`
  - `content`
  - `embedding`
  - `metadata` (luôn có `doc_id`)

### 3.2 Vì sao có `doc_id` trong metadata?

`doc_id` dùng để:

- lọc theo tài liệu
- xóa toàn bộ chunk của 1 tài liệu (`delete_document`)

Lưu ý:

- `doc.id` là id logic của tài liệu.
- id lưu vào Chroma (`storage_id`) phải unique mỗi lần add để tránh ghi đè khi add nhiều batch trùng `doc.id`.

### 3.3 Search chạy thế nào?

`search(query, top_k)`:

1. Lấy toàn bộ records (`_all_records`) từ Chroma hoặc RAM.
2. Embed query.
3. Tính điểm từng record bằng `_dot(query_emb, record_emb)`.
4. Sort giảm dần theo `score`.
5. Trả `top_k` kết quả, mỗi kết quả có `content`, `score`, `metadata`.

Vì `_mock_embed` đã chuẩn hóa vector, dot product ở đây tương đương cosine similarity.

### 3.4 `search_with_filter`

Luồng:

1. Lấy records.
2. Nếu có `metadata_filter`, chỉ giữ record thỏa **tất cả** cặp key-value.
3. Chạy lại cùng thuật toán search trên tập đã lọc.

Ví dụ:

- filter `{"department": "engineering"}` -> chỉ search trong tập engineering.

### 3.5 `delete_document(doc_id)`

- In-memory: loại bỏ record có `metadata["doc_id"] == doc_id`.
- Chroma:
  - thử query bằng `where={"doc_id": doc_id}` rồi xóa theo ids
  - nếu API không hỗ trợ đúng kiểu dữ liệu, fallback: lấy toàn bộ metadata rồi tự lọc ids để xóa.

### 3.6 Vì sao có `_to_float_list` và `_chroma_metadata`?

- `_to_float_list`: chuyển embedding từ kiểu numpy/list lồng về `list[float]` ổn định.
- `_chroma_metadata`: đảm bảo metadata value thuộc kiểu Chroma chấp nhận (`str/int/float/bool/None`), kiểu lạ thì ép `str`.

---

## 4) Logic trong `src/agent.py`

`KnowledgeBaseAgent` theo mẫu RAG đơn giản.

### 4.1 `__init__`

- Nhận `store` và `llm_fn`.
- Lưu lại để dùng khi trả lời.

### 4.2 `answer(question, top_k=3)`

1. Gọi `self._store.search(question, top_k=top_k)` lấy chunk liên quan nhất.
2. Ghép `content` của các chunk thành một block `Context`.
3. Tạo prompt gồm:
   - instruction: trả lời dựa trên context
   - context
   - question
4. Gọi `self._llm_fn(prompt)` và trả kết quả.

Nếu không retrieve được chunk nào, context sẽ là `"(no context retrieved)"`.

---

## 5) Luồng chạy tổng thể (từ file -> trả lời)

Luồng end-to-end (khi chạy `main.py`):

1. Load file `.md/.txt` thành list `Document`.
2. Chọn embedding backend (`mock`, `local`, hoặc `openai`).
3. Tạo `EmbeddingStore`.
4. `add_documents` -> embed + lưu records vào store.
5. `search(query, top_k)` để xem semantic search.
6. Tạo `KnowledgeBaseAgent`, gọi `answer(question, top_k)` để sinh câu trả lời.

---

## 6) Ví dụ 3 luồng cụ thể

## Luồng A — Semantic search cơ bản (không filter)

Input:

- Docs: `"Python is a high-level programming language"`, `"Vector databases store embeddings..."`.
- Query: `"What is Python?"`, `top_k=2`.

Các bước:

1. `add_documents` embed từng doc.
2. `search` embed query.
3. Tính score từng doc bằng dot product.
4. Sort score giảm dần.
5. Trả 2 doc điểm cao nhất.

Kết quả kỳ vọng:

- doc về Python đứng cao hơn doc về vector DB.

## Luồng B — Search có metadata filter

Input:

- 3 docs có metadata `department`: engineering/marketing/engineering.
- Query: `"programming"`, filter `{"department": "engineering"}`.

Các bước:

1. `search_with_filter` lấy toàn bộ records.
2. Lọc trước theo metadata.
3. Chỉ tính score trên tập engineering.
4. Trả top_k trong tập đã lọc.

Kết quả kỳ vọng:

- Không có kết quả từ marketing dù nội dung có thể gần nghĩa.

## Luồng C — RAG answer qua `KnowledgeBaseAgent`

Input:

- Question: `"Machine learning là gì?"`.
- `top_k=3`.

Các bước:

1. Agent gọi `store.search`.
2. Lấy 3 chunk tốt nhất ghép thành context.
3. Tạo prompt dạng:
   - instruction
   - context
   - question
4. Gọi `llm_fn(prompt)`.

Kết quả:

- LLM trả lời có cơ sở từ context đã retrieve (grounded hơn so với hỏi LLM “tay không”).

---

## 7) Điểm mạnh và giới hạn của phiên bản hiện tại

Điểm mạnh:

- Dễ hiểu, pass test đầy đủ.
- Kiến trúc rõ: chunking -> embed/store -> retrieve -> answer.
- Hỗ trợ cả Chroma và fallback in-memory.

Giới hạn:

- `main.py` hiện đang coi mỗi file là 1 document lớn (chưa tự tách section mặc định).
- Scoring dùng dot product trực tiếp; phù hợp với embedding đã normalize, nhưng với backend khác có thể cần chuẩn hóa thêm.
- Prompt agent còn đơn giản, chưa có citation rõ nguồn chunk.

---

## 8) Cách đọc code nhanh (gợi ý cho bạn)

Thứ tự nên đọc:

1. `src/models.py` (`Document`) để hiểu dữ liệu chuẩn.
2. `src/embeddings.py` để hiểu vector đến từ đâu.
3. `src/store.py` để hiểu retrieval core.
4. `src/agent.py` để hiểu RAG wrapping.
5. `src/chunking.py` để tối ưu dữ liệu đầu vào trước khi add vào store.

Nếu bạn muốn, mình có thể làm thêm một bản **“sequence diagram dạng text”** cho 3 luồng trên để bạn đưa thẳng vào slide báo cáo.
