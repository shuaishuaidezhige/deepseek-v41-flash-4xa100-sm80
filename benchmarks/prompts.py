"""Self-contained prompt sets for speculative-decoding-aware LLM throughput benchmarks.

Speculative decoding (DSpark) achieves very different acceptance rates across
predictable syntax (code, structured JSON/YAML/CSV) vs. free-form prose, so
benchmarking all three categories separately is essential.

Benchmark methodology inspired by domrockt/dsv41-sm80-hostkv.
"""

KINDS: dict[str, list[str]] = {
    "code": [
        "Write a Python function that parses an ISO-8601 duration string and returns total seconds, with extensive tests.",
        "Implement a thread-safe LRU cache in Go with TTL support, including unit tests.",
        "Write a Rust CLI that counts word frequencies in a file and prints the top 20, with tests.",
        "Write a TypeScript debounce and throttle utility with full type signatures and unit tests.",
    ],
    "structured": [
        "Output only JSON: an array of 40 fictional employees with id, name, email, department, salary, hire_date and skills (array).",
        "Output only YAML: an OpenAPI 3.1 spec for a bookstore API with books, authors and orders, full schemas and CRUD paths.",
        "Output only CSV with header: 60 rows of fictional orders with order_id, date, customer, product, quantity, unit_price, total, country.",
        "Output only JSON: a catalogue of 30 fictional laptops with nested specs (cpu, ram_gb, storage, display), price and ratings.",
    ],
    "prose": [
        "Write a long short story about a lighthouse keeper who finds a letter in a bottle. No lists, no headings.",
        "Write a detailed essay on how railways changed daily life in the 19th century. Flowing prose only.",
        "Write a long reflective travel report about a winter journey through Norway. Flowing prose only.",
        "Write a detailed essay on why people keep diaries. Flowing prose only.",
    ],
}

CHINESE_PROMPT = (
    "以日志聚合为主题，用中文写一篇不少于2500字的工程实践文章。"
    "结合实际案例，讨论架构选择、性能瓶颈、排错、部署与改进。不要列提纲，直接写正文。"
)
