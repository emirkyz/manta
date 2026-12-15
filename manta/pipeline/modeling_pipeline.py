"""Topic modeling pipeline for MANTA topic analysis."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .._functions.common_language.topic_extractor import topic_extract
from .._functions.nmf import run_nmf
from ..config import TopicAnalysisConfig
from ..utils.analysis.gensim_coherence import calculate_gensim_cv_coherence
from ..utils.export.save_doc_score_pair import save_doc_score_pair
from ..utils.export.save_word_score_pair import save_word_score_pair
from ..utils.export.save_s_matrix import save_s_matrix
from ..utils.console.console_manager import ConsoleManager, get_console
from ..utils.processing_utils import CachedData, PipelineContext


class ModelingPipeline:
    """Handles NMF topic modeling and analysis."""

    @staticmethod
    def perform_topic_modeling(
        cached_data: CachedData,
        config: TopicAnalysisConfig,
        ctx: PipelineContext,
        table_output_dir: Path,
    ) -> Tuple[Dict, Dict, Dict, Dict, Any]:
        """Perform NMF topic modeling and analysis.

        Args:
            cached_data: TF-IDF matrix, vocabulary, and text arrays from the data stage
            config: Typed analysis configuration
            ctx: Pipeline context with paths, db config, console, and runtime state
            table_output_dir: Directory for writing output files

        Returns:
            Tuple of (topic_word_scores, topic_doc_scores, coherence_scores, nmf_output, word_result)
        """
        _console = ctx.console or get_console()
        table_name = ctx.paths.table_name
        _console.print_status(f"Starting NMF processing ({config.nmf_method.upper()})...", "processing")

        if config.nmf_method == "dnmf":
            from .._functions.nmf.dynamic_nmf import run_dynamic_nmf
            nmf_output = run_dynamic_nmf(
                cached_data.tdm, cached_data.datetime_series, int(config.topic_count),
                config.topic_count if config.window_topic_count is None else config.window_topic_count,
                config.window_method, config.time_grouping or "year",
                window_k_candidates=config.window_k_candidates,
            )
        else:
            nmf_output = run_nmf(
                num_of_topics=int(config.topic_count),
                sparse_matrix=cached_data.tdm,
                norm_thresh=0.005,
                nmf_method=config.nmf_method,
            )

        if config.barebones:
            from ..utils.analysis.gensim_coherence import extract_relevance_top_words
            _console.print_status("Extracting relevance-scored top words (barebones mode)...", "processing")
            relevance_top_words = extract_relevance_top_words(
                h_matrix=nmf_output["H"],
                w_matrix=nmf_output["W"],
                vocabulary=cached_data.vocab,
                s_matrix=nmf_output.get("S"),
                lambda_val=0.6,
                top_n=config.words_per_topic,
            )
            coherence_scores = {"relevance": relevance_top_words}
            if table_output_dir and table_name:
                output_path = Path(table_output_dir)
                output_path.mkdir(parents=True, exist_ok=True)
                coherence_file = output_path / f"{table_name}_relevance_top_words.json"
                with open(coherence_file, "w", encoding="utf-8") as f:
                    json.dump(coherence_scores, f, indent=4, ensure_ascii=False)
                _console.print_debug(f"Relevance top words saved to: {coherence_file}", tag="COHERENCE")
            return {}, {}, coherence_scores, nmf_output, None

        _console.print_status("Extracting topics from NMF results...", "processing")

        extract_kwargs = dict(
            H=nmf_output["H"],
            W=nmf_output["W"],
            s_matrix=nmf_output.get("S"),
            topic_count=int(config.topic_count),
            vocab=cached_data.vocab,
            documents=cached_data.text_array,
            original_documents=cached_data.original_text_array,
            db_config=ctx.db_config,
            data_frame_name=table_name,
            word_per_topic=config.words_per_topic,
            include_documents=True,
            emoji_map=ctx.emoji_map,
        )
        if config.language == "TR":
            extract_kwargs["tokenizer"] = ctx.tokenizer

        word_result, document_result = topic_extract(**extract_kwargs)

        _console.print_status("Saving topic results...", "processing")

        topic_word_scores = save_word_score_pair(
            base_dir=None,
            output_dir=table_output_dir,
            table_name=table_name,
            topics_data=word_result,
            result=None,
            data_frame_name=table_name,
            topics_db_eng=ctx.db_config.topics_db_engine,
        )

        topic_doc_scores = save_doc_score_pair(
            document_result,
            base_dir=None,
            output_dir=table_output_dir,
            table_name=table_name,
            data_frame_name=table_name,
        )

        if "S" in nmf_output:
            _console.print_status("Saving S matrix...", "processing")
            save_s_matrix(
                s_matrix=nmf_output["S"],
                output_dir=table_output_dir,
                table_name=table_name,
                data_frame_name=table_name,
            )
            _console.print_status("Generating S matrix graph visualizations...", "processing")
            from ..utils.visualization.s_matrix_graph import visualize_s_matrix_graph
            visualize_s_matrix_graph(
                s_matrix=nmf_output["S"],
                output_dir=table_output_dir,
                table_name=table_name,
                threshold=0.01,
                layout="circular",
                create_interactive=False,
                create_heatmap=True,
            )

        _console.print_status("Calculating coherence scores...", "processing")

        coherence_results = calculate_gensim_cv_coherence(
            h_matrix=nmf_output["H"],
            w_matrix=nmf_output["W"],
            vocabulary=cached_data.vocab,
            documents=cached_data.text_array,
            s_matrix=nmf_output.get("S"),
            lambda_val=0.6,
            top_n_words=config.words_per_topic,
        )

        coherence_scores = {
            "relevance": coherence_results["topic_word_scores"],
            "gensim": {
                "c_v_average": coherence_results["c_v_average"],
                "c_v_per_topic": coherence_results["c_v_per_topic"],
                "u_mass_average": coherence_results["u_mass_average"],
                "u_mass_per_topic": coherence_results["u_mass_per_topic"],
            },
        }

        _console.print_status("Calculating simplified silhouette score...", "processing")
        try:
            import gc
            from ..utils.analysis.silhouette import calculate_simplified_silhouette
            silhouette_result = calculate_simplified_silhouette(nmf_output["W"])
            gc.collect()
            coherence_scores["silhouette"] = silhouette_result
            if silhouette_result["average"] is not None:
                _console.print_status(
                    f"Silhouette score: {silhouette_result['average']:.4f} "
                    f"({silhouette_result['n_assigned']}/{silhouette_result['n_total']} docs assigned)",
                    "success",
                )
        except Exception as e:
            _console.print_status(f"Silhouette calculation skipped: {e}", "warning")

        if table_output_dir and table_name:
            output_path = Path(table_output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            coherence_file = output_path / f"{table_name}_relevance_top_words.json"
            with open(coherence_file, "w", encoding="utf-8") as f:
                json.dump(coherence_scores, f, indent=4, ensure_ascii=False)
            _console.print_debug(f"Coherence scores saved to: {coherence_file}", tag="COHERENCE")

        return topic_word_scores, topic_doc_scores, coherence_scores, nmf_output, word_result
