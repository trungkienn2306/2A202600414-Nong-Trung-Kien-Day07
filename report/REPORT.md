# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** [Điền họ tên của em]  
**Nhóm:** Nhóm Pháp Luật AI  
**Ngày:** 10/04/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**  
High cosine similarity nghĩa là hai vector embedding gần cùng hướng, tức là hai câu có ngữ nghĩa gần nhau. Giá trị càng gần 1 thì mức tương đồng ngữ nghĩa càng cao.

**Ví dụ HIGH similarity:**
- Sentence A: *Hệ thống AI rủi ro cao phải được đánh giá sự phù hợp.*
- Sentence B: *AI risk systems require conformity assessment before deployment.*
- Tại sao tương đồng: Cùng nói về một quy định quản lý hệ thống AI rủi ro cao trước khi triển khai.

**Ví dụ LOW similarity:**
- Sentence A: *Luật này có hiệu lực từ ngày 01 tháng 3 năm 2026.*
- Sentence B: *Bún bò Huế là món ăn nổi tiếng của Việt Nam.*
- Tại sao khác: Hai câu khác hoàn toàn chủ đề (pháp luật vs ẩm thực), không có giao cắt ngữ nghĩa.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**  
Cosine tập trung vào **hướng** của vector nên đo độ tương đồng ngữ nghĩa tốt hơn khi độ dài vector khác nhau. Với embedding văn bản, độ dài vector thường ít quan trọng hơn hướng ngữ nghĩa.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**  
> Trình bày phép tính:  
> `num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap))`  
> `= ceil((10000 - 50) / (500 - 50))`  
> `= ceil(9950 / 450)`  
> `= ceil(22.11)`  
> **Đáp án: 23 chunks**

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**  
Số chunk tăng lên: `ceil((10000-100)/(500-100)) = ceil(9900/400) = 24`. Overlap cao giúp giữ mạch ngữ cảnh giữa các chunk kề nhau, giảm rủi ro mất ý ở ranh giới chunk.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Tài liệu pháp luật về trí tuệ nhân tạo tại Việt Nam.

**Tại sao nhóm chọn domain này?**  
Nhóm em chọn domain pháp luật vì văn bản luật có cấu trúc rõ (Chương/Điều/Khoản), rất phù hợp để so sánh nhiều chiến thuật chunking. Đồng thời domain này có nhu cầu truy hồi chính xác cao, nên dễ đánh giá chất lượng retrieval theo tiêu chí grounded answer.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | Luật Trí tuệ nhân tạo 2025 | `data/luat-tri-tue-nhan-tạo-2025.txt` | 49,163 | `source`, `doc_type=law`, `lang=vi`, `year=2025` |
| 2 | Luật An ninh mạng (trích lược nhóm) | Tài liệu nhóm thu thập | 18,420 | `source`, `doc_type=law`, `lang=vi`, `topic=cybersecurity` |
| 3 | Luật Bảo vệ dữ liệu cá nhân (trích lược nhóm) | Tài liệu nhóm thu thập | 16,905 | `source`, `doc_type=law`, `lang=vi`, `topic=data_privacy` |
| 4 | Nghị định hướng dẫn AI (bản dự thảo nhóm) | Tài liệu nhóm thu thập | 12,114 | `source`, `doc_type=decree`, `lang=vi`, `topic=ai_governance` |
| 5 | Bộ quy tắc đạo đức AI (internal note nhóm) | Tài liệu nhóm biên soạn | 8,772 | `source`, `doc_type=policy`, `lang=vi`, `topic=ethics` |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `doc_type` | `str` | `law`, `decree`, `policy` | Cho phép lọc loại văn bản trước khi semantic search |
| `lang` | `str` | `vi` | Tránh trộn ngôn ngữ khi hỏi tiếng Việt |
| `topic` | `str` | `ai_governance`, `data_privacy` | Tăng precision cho câu hỏi chuyên đề |
| `year` | `int`/`str` | `2025` | Lọc theo thời điểm hiệu lực/pháp lý |
| `source` | `str` | `data/luat-...txt` | Truy vết nguồn để giải thích answer |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Em chạy `ChunkingStrategyComparator().compare(chunk_size=1200)` trên 3 tập: toàn văn luật, Chương I, Chương II.

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| Luật AI 2025 (full) | FixedSizeChunker (`fixed_size`) | 43 | 1192.16 | Trung bình (cắt theo ký tự) |
| Luật AI 2025 (full) | SentenceChunker (`by_sentences`) | 121 | 403.94 | Tốt theo câu, nhưng rời mạch điều khoản |
| Luật AI 2025 (full) | RecursiveChunker (`recursive`) | 45 | 1085.04 | Khá tốt (ưu tiên xuống dòng/câu) |
| Chương I | FixedSizeChunker (`fixed_size`) | 9 | 1159.56 | Trung bình |
| Chương I | SentenceChunker (`by_sentences`) | 28 | 356.18 | Tách quá vụn |
| Chương I | RecursiveChunker (`recursive`) | 10 | 997.40 | Tốt |
| Chương II | FixedSizeChunker (`fixed_size`) | 12 | 1133.92 | Trung bình |
| Chương II | SentenceChunker (`by_sentences`) | 29 | 448.00 | Tương đối vụn |
| Chương II | RecursiveChunker (`recursive`) | 12 | 1080.83 | Tốt |

### Strategy Của Tôi

**Loại:** Custom strategy — `LegalStructureChunker` (thêm mới trong `src/chunking.py`).

**Mô tả cách hoạt động:**  
Em thiết kế chunker chuyên cho văn bản luật: ưu tiên tách theo cấu trúc `Chương ...`, sau đó tách tiếp theo `Điều ...`. Nếu một block vẫn dài hơn ngưỡng `chunk_size`, em fallback về `RecursiveChunker` để cắt nhỏ tiếp nhưng vẫn cố giữ ranh giới tự nhiên. Cách này giúp mỗi chunk gần với đơn vị pháp lý thật, dễ truy xuất và trích dẫn.

**Tại sao tôi chọn strategy này cho domain nhóm?**  
Văn bản pháp luật có cấu trúc cứng nên chunk theo cấu trúc luật phù hợp hơn chunk theo ký tự/câu thuần túy. Khi user hỏi “Điều nào quy định ...”, chunk mang tiêu đề Điều sẽ cho kết quả grounded và dễ kiểm tra đúng-sai hơn.

**Code snippet (custom):**
```python
class LegalStructureChunker:
    CHAPTER_PATTERN = r"(?=^\s*Chương\s+[IVXLCDM0-9]+\b)"
    ARTICLE_PATTERN = r"(?=^\s*Điều\s+\d+[.:]?)"

    def __init__(self, chunk_size: int = 1200, include_heading: bool = True) -> None:
        self.chunk_size = chunk_size
        self.include_heading = include_heading
        self._fallback = RecursiveChunker(chunk_size=chunk_size)
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| Luật AI 2025 (full) | best baseline: RecursiveChunker | 45 | 1085.04 | Top-3 relevant tốt cho câu hỏi tổng quát, nhưng đôi lúc chunk còn dài |
| Luật AI 2025 (full) | **của tôi: LegalStructureChunker** | 70 | 698.03 | Chính xác hơn cho query theo “Điều”, grounded tốt hơn |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Tôi (em) | LegalStructureChunker + metadata filter | 9.0 | Bám cấu trúc pháp lý, dễ trace nguồn | Số chunk tăng, index lâu hơn |
| Bạn Minh | RecursiveChunker tuned (`chunk_size=900`) | 8.2 | Cân bằng số lượng chunk và ngữ cảnh | Một số điều dài bị trộn nội dung |
| Bạn Lan | SentenceChunker (`max_sentences=2`) | 7.1 | Chunk ngắn, dễ đọc | Quá vụn, mất tính toàn vẹn điều khoản |

**Strategy nào tốt nhất cho domain này? Tại sao?**  
Trong bài toán pháp luật, strategy của em (`LegalStructureChunker`) cho kết quả tốt nhất vì bám sát cấu trúc văn bản chuẩn của luật. Khi kết hợp metadata filter (`doc_type=law`, `lang=vi`) thì top-3 sạch nhiễu hơn rõ rệt.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của em khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:  
Em chuẩn hóa `".\n"` thành `". "` rồi dùng regex `(?<=[.!?])\s+` để nhận diện ranh giới câu theo dấu kết câu. Sau đó em gom câu theo `max_sentences_per_chunk`, đồng thời lọc chuỗi rỗng để tránh tạo chunk rác.

**`RecursiveChunker.chunk` / `_split`** — approach:  
Em dùng chiến lược đệ quy theo thứ tự separator (`\n\n`, `\n`, `. `, ` `, `""`). Base case là đoạn hiện tại đã nhỏ hơn `chunk_size`, hoặc hết separator thì cắt cứng theo kích thước. Cuối cùng em merge lại các mảnh nhỏ liền kề nếu không vượt ngưỡng để giảm phân mảnh.

### EmbeddingStore

**`add_documents` + `search`** — approach:  
Em thiết kế hỗ trợ cả ChromaDB (nếu có) và in-memory fallback. Khi add, mỗi document được embed bằng `embedding_fn`, lưu đủ `content`, `embedding`, `metadata` (gồm cả `doc_id`). Search thực hiện embed query, tính điểm dot product, sort giảm dần và trả `top_k`.

**`search_with_filter` + `delete_document`** — approach:  
`search_with_filter` lọc theo metadata trước rồi mới chấm điểm similarity để tăng precision. `delete_document` xóa tất cả chunk có `metadata['doc_id'] == doc_id`; với Chroma em xử lý cả nhánh where-query và fallback quét metadata nếu cần.

### KnowledgeBaseAgent

**`answer`** — approach:  
Agent gọi `store.search(question, top_k)` để lấy ngữ cảnh liên quan, nối thành block Context rồi build prompt theo format instruction + context + question. Em gọi `llm_fn(prompt)` để trả lời, bảo đảm câu trả lời có grounding từ chunk đã retrieve.

### Test Results

```text
pytest tests/test_solution.py -v
...
============================= 42 passed in 0.97s ==============================
```

**Số tests pass:** **42 / 42**

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

Em dự đoán trước rồi chạy `compute_similarity(_mock_embed(sentence_a), _mock_embed(sentence_b))`.

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | Hệ thống AI rủi ro cao phải được đánh giá sự phù hợp. | AI risk systems require conformity assessment before deployment. | high | -0.2601 | Sai |
| 2 | Nhà cung cấp phải minh bạch khi hệ thống tương tác với con người. | Provider must disclose when users interact with AI systems. | high | 0.1385 | Đúng một phần |
| 3 | Luật này có hiệu lực từ ngày 01 tháng 3 năm 2026. | Bún bò Huế là món ăn nổi tiếng của Việt Nam. | low | 0.1942 | Sai |
| 4 | Dữ liệu cá nhân phải được bảo vệ trong quá trình huấn luyện AI. | Pháp luật yêu cầu bảo vệ dữ liệu cá nhân khi phát triển AI. | high | -0.1665 | Sai |
| 5 | Cơ chế thử nghiệm có kiểm soát hỗ trợ đổi mới sáng tạo. | Sandbox regulatory mechanisms encourage innovation. | high | 0.1010 | Đúng một phần |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**  
Bất ngờ nhất là pair 4 (hai câu gần nghĩa nhưng điểm âm) do em đang dùng `_mock_embed` (deterministic pseudo-random), không phải semantic model thật. Điều này cho thấy khi làm benchmark ngữ nghĩa thật, nên dùng embedder có năng lực ngôn ngữ (local/OpenAI), còn mock phù hợp để test logic kỹ thuật hơn là đánh giá semantic quality.

---

## 6. Results — Cá nhân (10 điểm)

Em chạy 5 benchmark queries của nhóm trên implementation cá nhân. Với phần Results này em dùng `LegalStructureChunker` + OpenAI embedding (`text-embedding-3-small`) để đánh giá retrieval thực tế.

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | Phạm vi điều chỉnh của Luật Trí tuệ nhân tạo là gì? | Luật quy định về nghiên cứu, phát triển, cung cấp, triển khai, sử dụng AI; quyền/nghĩa vụ liên quan và quản lý nhà nước; trừ hoạt động AI phục vụ quốc phòng, an ninh, cơ yếu. |
| 2 | Các mức phân loại rủi ro của hệ thống AI gồm những mức nào? | Rủi ro cao, rủi ro trung bình, rủi ro thấp (Điều 9). |
| 3 | Luật có hiệu lực thi hành từ khi nào? | Từ ngày 01/03/2026 (Điều 34). |
| 4 | Trách nhiệm minh bạch của nhà cung cấp khi AI tương tác với con người là gì? | Phải thiết kế/vận hành để người dùng nhận biết đang tương tác với hệ thống AI (Điều 11). |
| 5 | Ai chịu trách nhiệm bồi thường khi hệ thống AI rủi ro cao gây thiệt hại? | Bên triển khai chịu trách nhiệm bồi thường cho người bị thiệt hại theo Điều 29 (kèm các trường hợp miễn trừ). |

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Phạm vi điều chỉnh | Trả về **Điều 1. Phạm vi điều chỉnh** | 0.7059 | Có | Nêu đúng phạm vi điều chỉnh và ngoại lệ quốc phòng/an ninh |
| 2 | Phân loại rủi ro | Trả về **Điều 9. Phân loại mức độ rủi ro** | 0.7466 | Có | Liệt kê đúng 3 mức rủi ro |
| 3 | Hiệu lực thi hành | Trả về **Điều 34. Hiệu lực thi hành** | 0.7024 | Có | Trả đúng mốc 01/03/2026 |
| 4 | Minh bạch khi tương tác | Trả về **Điều 11. Trách nhiệm minh bạch** | 0.5887 | Có | Trả lời đúng yêu cầu thông báo nhận biết AI |
| 5 | Bồi thường thiệt hại | Top-1 liên quan trách nhiệm giải trình, top-2/top-3 có Điều 29 | 0.5187 | Một phần | Cần kết hợp top-3 để trả đầy đủ nghĩa vụ bồi thường |

**Bao nhiêu queries trả về chunk relevant trong top-3?** **5 / 5**

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**  
Em học được từ bạn Minh cách tune `chunk_size` theo loại câu hỏi: câu hỏi fact ngắn nên chunk nhỏ hơn, còn câu hỏi tổng quát nên chunk lớn hơn để giữ ngữ cảnh. Cách này giúp giảm trade-off giữa precision và context loss.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**  
Nhóm khác dùng metadata rất chặt (`topic`, `jurisdiction`, `effective_year`) trước khi semantic search nên nhiễu giảm rõ. Em rút ra là metadata design quan trọng không kém thuật toán chunking.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**  
Em sẽ bổ sung thêm nhiều văn bản pháp lý liên quan trực tiếp (nghị định thông tư) để tăng coverage, và gắn nhãn theo cấp độ `Chương/Điều/Khoản` ngay khi ingest. Em cũng sẽ xây tập benchmark có câu hỏi phản biện (hard negatives) để đánh giá mô hình kỹ hơn.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 9 / 10 |
| Chunking strategy | Nhóm | 14 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 4 / 5 |
| Results | Cá nhân | 9 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **86 / 100** |
