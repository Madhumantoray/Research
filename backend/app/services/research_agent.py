import logging
import itertools
import asyncio
import json
import hashlib
from typing import Optional, Dict, Any, List

from bs4 import BeautifulSoup
import httpx
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.config import settings

logger = logging.getLogger(__name__)


class ResearchAgent:
    def __init__(self):
        self.search = DuckDuckGoSearchRun()
        self.llm = None
        if settings.GOOGLE_API_KEY:
            logger.info("ResearchAgent initialized with Google API Key")
            self.llm = ChatGoogleGenerativeAI(
                google_api_key=settings.GOOGLE_API_KEY,
                model="gemini-2.0-flash",
                temperature=0.3,
                convert_system_message_to_human=True
            )
        else:
            logger.error("GOOGLE_API_KEY NOT FOUND in settings! Multilingual features will be disabled.")

    async def search_articles(self, query: str) -> str:
        """Search for articles using DuckDuckGo. Returns the raw result string."""
        try:
            results = self.search.run(query)
            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return "No results found due to error."

    async def extract_content(self, url: str) -> str:
        """Extract main text content from a given URL using BeautifulSoup."""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            async with httpx.AsyncClient() as client:
                resp = await client.get(url, headers=headers, timeout=10.0)
            if resp.status_code != 200:
                return f"Failed to fetch content. Status code: {resp.status_code}"

            soup = BeautifulSoup(resp.content, 'html.parser')

            article = soup.find('article')
            if article:
                text = article.get_text(separator='\n\n', strip=True)
            else:
                for script in soup(["script", "style", "nav", "footer", "header"]):
                    script.extract()
                text = soup.get_text(separator='\n\n', strip=True)

            return text[:10000]

        except Exception as e:
            logger.error(f"Extraction failed for {url}: {e}")
            return f"Error extracting content: {e}"

    async def translate_content(self, text: str, target_language: str) -> str:
        """Translate the text to the target language using LLM."""
        if not self.llm:
            return "[Error: Missing Google API Key] Unable to perform translation."

        try:
            template = """You are a professional translator.
            Translate the following academic/technical text into {language}.
            Maintain the original technical meaning and tone.

            Text:
            {text}
            """
            prompt = ChatPromptTemplate.from_template(template)
            chain = prompt | self.llm | StrOutputParser()
            translated = await chain.ainvoke({"language": target_language, "text": text})
            return translated
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            return f"Error during translation: {e}"

    async def search_only(self, query: str, limit: int = 10) -> list:
        """Search for articles using DuckDuckGo and return structured list."""
        try:
            from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
            wrapper = DuckDuckGoSearchAPIWrapper()
            academic_query = f"{query} academic research paper -site:wikipedia.org"
            logger.info(f"Performing academic search with query: {academic_query}")
            results = wrapper.results(academic_query, max_results=limit)
            return results
        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            return []

    async def process_request(self, query: str, target_language: str) -> Dict[str, Any]:
        """Search → extract → translate (used by /api/research/process)."""
        results = await self.search_only(query, limit=1)
        if not results:
            return {"error": "No results found"}

        top_result = results[0]
        url = top_result.get('link')
        title = top_result.get('title')
        snippet = top_result.get('snippet')

        extracted_text = await self.extract_content(url)
        translated_text = await self.translate_content(extracted_text, target_language)

        return {
            "query": query,
            "title": title,
            "url": url,
            "snippet": snippet,
            "original_content_preview": extracted_text[:500] + "...",
            "translated_content": translated_text
        }

    async def translate_article(self, url: str, target_language: str) -> Dict[str, Any]:
        """Extract content from a specific URL and translate it."""
        extracted_text = await self.extract_content(url)
        translated_text = await self.translate_content(extracted_text, target_language)
        return {
            "url": url,
            "original_content_preview": extracted_text[:500] + "...",
            "translated_content": translated_text
        }

    async def generate_multilingual_queries(self, topic: str, target_languages: list = None) -> Dict[str, str]:
        """Translate the search topic into multiple languages to find global sources."""
        if not self.llm:
            return {"English": topic}

        if target_languages is None:
            target_languages = [
                "Chinese", "Russian", "French", "German", "Spanish",
                "Japanese", "Arabic", "Hindi", "Portuguese"
            ]

        try:
            prompt = f"""
            Translate the research topic "{topic}" into the following languages: {', '.join(target_languages)}.
            Return ONLY a JSON object where keys are language names (in English) and values are the translated topic.
            Include the original English topic with key "English".
            Example: {{"English": "Nuclear Energy", "Spanish": "Energía Nuclear", ...}}
            """
            response = await self.llm.ainvoke(prompt)
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            queries = json.loads(content)
            return queries
        except Exception as e:
            logger.error(f"Multilingual query generation failed: {e}", exc_info=True)
            return {"English": topic}

    async def translate_results(self, results: list, target_language: str) -> list:
        """Batch-translate titles/snippets back to the user's preferred language."""
        if not self.llm or not results:
            return results

        processed_results = []
        try:
            minified_results = [{"id": i, "t": r['title'], "s": r['snippet']} for i, r in enumerate(results)]
            prompt = f"""
            You are a translator. Translate the 't' (title) and 's' (snippet) values in the following JSON to {target_language}.
            Return ONLY the valid JSON list. Do not change structure or IDs.

            JSON:
            {json.dumps(minified_results, ensure_ascii=False)}
            """
            response = await self.llm.ainvoke(prompt)
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            translated_minified = json.loads(content)
            result_map = {item['id']: item for item in translated_minified}

            for i, res in enumerate(results):
                if i in result_map:
                    res['original_title'] = res.get('title')
                    res['original_snippet'] = res.get('snippet')
                    if result_map[i].get('t'):
                        res['title'] = result_map[i].get('t')
                    if result_map[i].get('s'):
                        res['snippet'] = result_map[i].get('s')
                    res['original_language_source'] = res.get('source_language', 'Unknown')
                    res['is_translated'] = True
                    res['translation_target'] = target_language

                if 'id' not in res:
                    res['id'] = hashlib.md5(res.get('link', '').encode()).hexdigest()

                processed_results.append(res)

            return processed_results

        except Exception as e:
            logger.error(f"Result batch translation failed: {e}")
            return results

    async def global_search(
        self,
        query: str,
        user_language: str = "English",
        offset: int = 0,
        limit: int = 20,
        use_ranking: bool = True,
        lambda_param: float = 0.65,
    ) -> list:
        """
        Comprehensive global search pipeline:
        1. Generate queries in 10+ languages (Gemini)
        2. Run parallel DuckDuckGo searches
        3. Interleave + deduplicate
        4. [ML] HybridRanker (HMDR) — Semantic similarity + MMR diversity,
           applied to the whole candidate set
           lambda_param controls the Relevance ↔ Diversity balance:
           1.0 = pure semantic relevance | 0.0 = pure diversity
        5. Paginate the ranked candidates (offset/limit)
        6. Translate the requested page to user language (Gemini batch)
        7. [ML] TopicClusterer — KMeans on embeddings + LLM labels
        8. [ML] Keyword extraction — TF-IDF (local)
        """
        # Step 1: Generate multilingual queries
        logger.info(f"Generating multilingual queries for: {query}")
        queries_map = await self.generate_multilingual_queries(query)
        logger.info(f"Queries generated: {list(queries_map.keys())}")

        # Step 2: Parallel searches (100 results per language)
        from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
        wrapper = DuckDuckGoSearchAPIWrapper()

        async def run_lang_search(lang, q):
            try:
                search_q = f"{q} -site:wikipedia.org"
                loop = asyncio.get_running_loop()
                results = await loop.run_in_executor(
                    None, lambda: wrapper.results(search_q, max_results=100)
                )
                for r in results:
                    r['source_language'] = lang
                return results
            except Exception as e:
                logger.error(f"Search failed for {lang}: {e}")
                return []

        tasks = [run_lang_search(lang, q) for lang, q in queries_map.items()]
        results_lists = await asyncio.gather(*tasks)

        # Step 3: Interleave for diversity + deduplicate
        interleaved = [
            x for x in itertools.chain.from_iterable(itertools.zip_longest(*results_lists))
            if x is not None
        ]
        seen_links = set()
        unique_results = []
        for r in interleaved:
            if r['link'] not in seen_links:
                seen_links.add(r['link'])
                unique_results.append(r)

        if not unique_results:
            return []

        # Step 4: ML — HybridRanker / HMDR (MMR + Semantic Similarity)
        # Rank the full candidate set, then paginate. MMR has to pick the best
        # `limit` papers out of every candidate, so slicing first would only
        # reorder the page the search engines happened to return first.
        ranked_results = unique_results
        if use_ranking:
            try:
                from app.services.ranking_service import hybrid_ranker
                logger.info(
                    "Running HMDR (Hybrid Multilingual Diversity-Aware Ranking) over %d candidates | lambda=%.2f",
                    len(unique_results),
                    lambda_param
                )
                ranked_results = hybrid_ranker.rank(
                    query=query,
                    papers=unique_results,
                    lambda_param=lambda_param,
                )
                logger.info("HMDR ranking complete.")
            except Exception as e:
                logger.error(f"Ranking failed (non-fatal): {e}", exc_info=True)

        # Step 5: Paginate the ranked candidates
        if offset >= len(ranked_results):
            return []
        page = ranked_results[offset: offset + limit]

        # Step 6: Translate the requested page to user language
        translated = await self.translate_results(page, user_language)

        # Step 7: ML — Topic Clustering
        if translated:
            try:
                from app.services.clustering_service import topic_clusterer
                logger.info("Running topic clustering...")
                translated = topic_clusterer.cluster(translated)
                logger.info("Clustering complete.")
            except Exception as e:
                logger.error(f"Clustering failed (non-fatal): {e}", exc_info=True)

        # Step 8: ML — Keyword Extraction (TF-IDF, local)
        if translated:
            try:
                from app.services.nlp_service import nlp_service
                translated = await nlp_service.batch_enrich(translated, summarize=False)
            except Exception as e:
                logger.error(f"Keyword extraction failed (non-fatal): {e}", exc_info=True)

        return translated


research_agent = ResearchAgent()
