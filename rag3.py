import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_community.llms import Ollama 
from langchain_core.prompts import ChatPromptTemplate

LOCAL_SLM_MODEL = "mistral" 
DATA_PATH = "data.json" 



class CourseEmbeddingEngine:
    def __init__(self, json_path=DATA_PATH,
                 embed_model="all-MiniLM-L6-v2",
                 rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                 index_path="course_index.faiss",
                 emb_cache="embeddings.npy"):
        self.json_path = json_path
        self.embed_model = SentenceTransformer(embed_model)
        self.rerank_model = CrossEncoder(rerank_model)
        self.index_path = index_path
        self.emb_cache = emb_cache
        self.courses = []
        self.corpus = []
        self.embeddings = None
        self.index = None

        self.load_data()
        self.prepare_corpus()

        if os.path.exists(self.index_path) and os.path.exists(self.emb_cache):
            self.load_index()
        else:
            self.build_index()
            self.save_index()

    def load_data(self):
        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for category, items in data.items():
            for course in items:
                self.courses.append({ 
                    "course_code": course.get("Course Code", ""),
                    "course_name": course.get("Course Title", ""),
                    "course_type": course.get("Course Type", ""),
                    "credits": course.get("Credits", ""),
                    "category": course.get("Category", category)
                })

    def prepare_corpus(self):
        def text_repr(course):
            return (
                f"{course['course_name']} ({course['course_code']}) - "
                f"{course['course_type']}, {course['credits']} credits, "
                f"Category: {course['category']}"
            )
        self.corpus = [text_repr(c) for c in self.courses]

    def build_index(self):
        print("[INFO] Building embeddings and FAISS index...")
        self.embeddings = self.embed_model.encode(self.corpus, convert_to_numpy=True)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)
        print(f"[INFO] Index built with {len(self.courses)} courses.")

    def save_index(self):
        faiss.write_index(self.index, self.index_path)
        np.save(self.emb_cache, self.embeddings)
        print("[INFO] Index and embeddings saved.")

    def load_index(self):
        self.index = faiss.read_index(self.index_path)
        self.embeddings = np.load(self.emb_cache)
        print("[INFO] Existing FAISS index and embeddings loaded.")

    def search(self, query, top_k=5, filters=None, rerank=True):
        abbrev_map = {
            "ai": "artificial intelligence",
            "ml": "machine learning",
            "dl": "deep learning",
            "nlp": "natural language processing",
            "iot": "internet of things",
            "dbms": "database systems",
            "os": "operating systems",
            "dsa": "data structures and algorithms",
            "cn": "computer networks",
            "cv": "computer vision"
        }
        q_lower = query.lower().strip()
        if q_lower in abbrev_map: query = abbrev_map[q_lower]

        q_emb = self.embed_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(q_emb, 20) 


        all_semantic_candidates = []
        for idx, dist in zip(indices[0], distances[0]):
            course = self.courses[idx] 
            all_semantic_candidates.append({
                "context": self.corpus[idx], 
                "course_code": course["course_code"],
                "course_name": course["course_name"],
                "credits": course["credits"],
                "category": course["category"],
                "distance": float(dist)
            })

        if filters:
            filtered_candidates = []
            for c in all_semantic_candidates:
                match = all(str(c.get(k, "")).lower() == str(v).lower()
                            for k, v in filters.items())
                if match:
                    filtered_candidates.append(c)
            
            if filtered_candidates:
                print(f"[INFO] Filter {filters} matched {len(filtered_candidates)} results.")
                candidates = filtered_candidates
            else:
                print(f"[INFO] Filter {filters} matched 0 results. Ignoring filter and using semantic matches.")
                candidates = all_semantic_candidates
        else:
            candidates = all_semantic_candidates

        if rerank and candidates:
            pairs = [[query, c["context"]] for c in candidates]
            scores = self.rerank_model.predict(pairs)
            for i, s in enumerate(scores): candidates[i]["rerank_score"] = float(s)
            candidates = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
            candidates = [c for c in candidates if c["rerank_score"] > -5] 
        
        return candidates[:top_k]
    
LLM_PARSING_SCHEMA = {
    "search_query": "Core subject matter for vector search (e.g., 'deep learning', 'computer vision')",
    "filters": {
        "credits": "Integer value if specified (e.g., 4)",
        "course_type": "String value if specified (e.g., 'Elective', 'Core')",
        "category": "String value if specified (e.g., 'CSE', 'Math')"
    },
    "is_multi_step": "Boolean: True if the query asks about relationships (e.g., 'prerequisites of X', 'outcomes of Y'), False otherwise."
}

LLM_PARSING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", f"You are a filter extraction tool. Analyze the user's question and extract the necessary fields into a JSON object. Only include fields if they are explicitly mentioned or clearly implied. Use this JSON schema: {LLM_PARSING_SCHEMA}"),
    ("human", "{query}"),
])
QUERY_REFINEMENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an expert query generator. Given the original question and the first step of retrieved context, generate a single, simple, new search query that will find the missing piece of information (e.g., 'prerequisites for CS 402'). Output ONLY the new, refined query. If the query contains words like 'category', etc and it could'nt be retrieved, use the first prompt's answer to check for it."),
    ("human", "Original Question: {original_question}\nFirst Context:\n{context}"),
])

RAG_SYSTEM_PROMPT = "You are a University Course Catalog Assistant. Answer the user query STRICTLY based on the provided course context. If the context is insufficient, state clearly that the information could not be found. Format the final answer clearly."
FINAL_RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    ("human", "Question: {question}\n\nContext:\n{context}"),
])


def run_full_pipeline(query: str, retriever: CourseEmbeddingEngine, llm: Ollama) -> str:
    """Combines Hybrid Search, Multi-Step Logic, and SLM Generation."""
    
    filters = {}
    if "4 credits" in query.lower(): filters['credits'] = 4
    if "course code" in query.lower(): filters['course_code'] = query.split("course code")[-1].strip().split(" ")[0]
    
    retrieved_courses_step1 = retriever.search(query, filters=filters, top_k=2)
    context_step1 = "\n---\n".join([c["context"] for c in retrieved_courses_step1])
    
    final_context = context_step1
    
    is_multistep = "prerequisite" in query.lower() and retrieved_courses_step1 

    if is_multistep:
        print("-> Detected multi-step query. Starting iterative reasoning...")
        
        refinement_chain = QUERY_REFINEMENT_PROMPT | llm
        new_query = refinement_chain.invoke({"original_question": query, "context": context_step1}).strip()
        print(f"-> Generated next query: {new_query}")

        retrieved_courses_step2 = retriever.search(new_query, top_k=1)
        context_step2 = "\n---\n".join([c["context"] for c in retrieved_courses_step2])
        
        final_context = f"{context_step1}\n\n--- SECOND SEARCH CONTEXT FOR: {new_query} ---\n\n{context_step2}"
    
    RAG_PROMPT = ChatPromptTemplate.from_messages([("system", RAG_SYSTEM_PROMPT), ("human", "Question: {question}\n\nContext:\n{context}"),])
    final_chain = RAG_PROMPT | llm
    
    response = final_chain.invoke({"question": query, "context": final_context})
    return response

if __name__ == "__main__":
    print("Initializing Course RAG System...")
    retriever = CourseEmbeddingEngine()
    llm = Ollama(model=LOCAL_SLM_MODEL)
    
    query_1 = "Show me 4 credits electives related to artificial intelligence, and give their course codes."
    print(f"\nQUERY 1: {query_1}")
    answer_1 = run_full_pipeline(query_1, retriever, llm)
    print("\n--- FINAL ANSWER (SLM Synthesis) ---")
    print(answer_1)

    query_2 = " Tell me the category and credits of the prerequisites for Essence of Traditional Knowledge."
    print(f"\nQUERY 2: {query_2}")
    answer_2 = run_full_pipeline(query_2, retriever, llm)
    print("\n--- FINAL ANSWER (SLM Synthesis) ---")
    print(answer_2)