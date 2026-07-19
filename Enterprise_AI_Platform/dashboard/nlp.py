import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from config import logger
from utils.helper import render_page_header, render_kpi_card, render_section_title, render_status_badge, get_chart_layout, CHART_ACCENT, CHART_SECONDARY
from utils.loader import DatasetLoader
from natural_language.preprocessing import TextPreprocessor
from natural_language.embeddings import EmbeddingWorkspace
from natural_language.sentiment import SentimentAnalyzer
from natural_language.ner import NamedEntityRecognizer

def render() -> None:
    """
    Renders the Sentiment & Feedback Engine dashboard (Module B).
    Includes training classifiers, extracting keyword stats, rendering WordCloud,
    mapping embeddings into 2D PCA plots, and a live user text analyser.
    """
    try:
        logger.info("Rendering NLP Analysis dashboard page.")
        render_page_header(
            "NLP Analysis",
            "Sentiment & Feedback Engine — Text Intelligence Pipeline",
            "Amazon Reviews Dataset"
        )

        # Load dataset
        df = DatasetLoader.load_dataset("amazon_reviews")
        if df is None:
            return

        st.markdown(render_status_badge("✓ Dataset Loaded", "success"), unsafe_allow_html=True)

        # Robust text column selection (preferring reviews.text or other actual text content over dates/metadata)
        text_col = None
        preferred_text = ["reviews.text", "review_text", "text", "body", "comment", "content", "review"]
        for pref in preferred_text:
            for col in df.columns:
                if col.lower() == pref:
                    text_col = col
                    break
            if text_col:
                break
        
        if not text_col:
            candidates = []
            for col in df.columns:
                col_lower = col.lower()
                if any(x in col_lower for x in ["text", "body", "comment", "content", "review"]):
                    if not any(x in col_lower for x in ["date", "recommend", "helpful", "rating", "url", "user", "id", "asin", "color", "price", "size"]):
                        candidates.append(col)
            if candidates:
                text_col = candidates[0]
            else:
                text_cols = [c for c in df.columns if any(x in c.lower() for x in ["text", "body", "review", "comment", "content"])]
                text_col = text_cols[0] if text_cols else df.columns[0]

        rating_cols = [c for c in df.columns if any(x in c.lower() for x in ["rating", "score", "overall", "star"])]
        rating_col = rating_cols[0] if rating_cols else (df.columns[1] if len(df.columns) > 1 else None)

        # Let user inspect dataset
        with st.expander("📋 Inspect Reviews Dataset"):
            st.write(f"Detected Text Column: `{text_col}` | Detected Rating Column: `{rating_col}`")
            st.dataframe(df.head(200), use_container_width=True)

        # Clean data (remove NaNs)
        df_clean = df[[text_col]].dropna()
        if rating_col and rating_col in df.columns:
            df_clean[rating_col] = df[rating_col].fillna(3.0)
        else:
            df_clean["rating_dummy"] = 4.0
            rating_col = "rating_dummy"

        # Limit rows for fast training
        st.sidebar.subheader("⚙️ NLP Training Controls")
        sample_size = st.sidebar.slider("Training Sample Size:", min_value=50, max_value=12000, value=10000, step=500)

        df_sample = df_clean.head(sample_size)
        corpus = df_sample[text_col].astype(str).tolist()
        ratings = df_sample[rating_col].astype(float).tolist()

        # Initialize processors
        preprocessor = TextPreprocessor()
        ner = NamedEntityRecognizer()

        # 1. Train models and cache tokenization in session state to prevent slow recalculation on every render
        state_key = f"nlp_workspace_{sample_size}"
        if state_key not in st.session_state:
            with st.spinner("Tokenizing corpus and training models..."):
                tokenized_corpus = [preprocessor.preprocess_pipeline(text) for text in corpus]
                
                workspace = EmbeddingWorkspace()
                # TF-IDF
                workspace.fit_tfidf(corpus)
                # Word2Vec
                workspace.fit_word2vec(tokenized_corpus)
                # GloVe-Alt (use default sample_size=10000, min_count=2)
                workspace.fit_glove_alternative(tokenized_corpus, sample_size=sample_size, min_count=2)

                # Sentiment Model
                sentiment_model = SentimentAnalyzer()
                sentiment_model.fit(corpus, ratings)

                # Store metrics for UI
                st.session_state[state_key] = {
                    "workspace": workspace,
                    "sentiment": sentiment_model,
                    "tokenized_corpus": tokenized_corpus,
                    "metrics": {
                        "reviews_processed": len(tokenized_corpus),
                        "vocab_size": getattr(workspace, "_glove_vocab_size", 0),
                        "embedding_dim": 100
                    }
                }

        workspace = st.session_state[state_key]["workspace"]
        sentiment_model = st.session_state[state_key]["sentiment"]
        tokenized_corpus = st.session_state[state_key]["tokenized_corpus"]
        metrics = st.session_state[state_key].get("metrics", {})

        # Dashboard Tabs
        tab1, tab2, tab3 = st.tabs(["📊 Sentiment & Keywords", "🌀 Word Embedding Space", "🔍 Live Text Analyzer"])

        with tab1:
            render_section_title("Feedback Overview & Ratings")

            # KPI Cards for feedback stats
            col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
            with col_kpi1:
                if rating_col != "rating_dummy":
                    avg_rating = df_sample[rating_col].mean()
                    render_kpi_card("Average Rating", f"{avg_rating:.2f} ★", "Out of 5 stars", "up")
                else:
                    render_kpi_card("Average Rating", "N/A", "No rating column", "up")
            with col_kpi2:
                word_counts = df_sample[text_col].astype(str).apply(lambda x: len(x.split()))
                avg_word_count = word_counts.mean()
                render_kpi_card("Average Review Length", f"{avg_word_count:.1f} words", "Word Count per Review", "up")
            with col_kpi3:
                total_reviews = len(df_sample)
                render_kpi_card("Total Analyzed Reviews", f"{total_reviews}", "Sample Size", "up")
            
            st.markdown("")

            # Review scores plot if ratings are present
            col_plt1, col_plt2 = st.columns(2)

            with col_plt1:
                render_section_title("Distribution of Review Scores")
                if rating_col != "rating_dummy":
                    fig_rat = px.histogram(
                        df_sample,
                        x=rating_col,
                        nbins=5,
                        color_discrete_sequence=[CHART_ACCENT]
                    )
                    chart_layout = get_chart_layout()
                    chart_layout.update(xaxis_title="Star Rating", yaxis_title="Count")
                    fig_rat.update_layout(**chart_layout)
                    st.plotly_chart(fig_rat, use_container_width=True)
                else:
                    st.info("No rating scores column detected in CSV to plot distribution.")

            with col_plt2:
                # Word Cloud
                render_section_title("Review Word Cloud")
                try:
                    all_text = " ".join([" ".join(tokens) for tokens in tokenized_corpus if tokens])
                    if all_text.strip():
                        wordcloud = WordCloud(
                            width=800,
                            height=400,
                            background_color="#FFFFFF",
                            colormap="RdPu",
                            max_words=100
                        ).generate(all_text)

                        fig, ax = plt.subplots(figsize=(8, 4))
                        ax.imshow(wordcloud, interpolation="bilinear")
                        ax.axis("off")
                        fig.patch.set_facecolor('#FFFFFF')
                        st.pyplot(fig)
                    else:
                        st.warning("Not enough text data to generate Word Cloud.")
                except Exception as cloud_ex:
                    logger.error(f"Failed to generate Word Cloud: {str(cloud_ex)}")
                    st.error("Failed to render Word Cloud widget.")

            st.markdown("")
            col_plt3, col_plt4 = st.columns(2)
            
            with col_plt3:
                render_section_title("Distribution of Review Word Counts")
                try:
                    word_counts_df = pd.DataFrame({"Word Count": word_counts})
                    fig_wc = px.histogram(
                        word_counts_df,
                        x="Word Count",
                        color_discrete_sequence=[CHART_SECONDARY]
                    )
                    chart_layout = get_chart_layout()
                    chart_layout.update(xaxis_title="Word Count per Review", yaxis_title="Number of Reviews")
                    fig_wc.update_layout(**chart_layout)
                    st.plotly_chart(fig_wc, use_container_width=True)
                except Exception as wc_ex:
                    logger.error(f"Failed Word Count Distribution display: {str(wc_ex)}")
                    st.error("Could not calculate Review Word Count distribution.")

            with col_plt4:
                render_section_title("Sentiment & Keywords")
                # Show embedding metrics if available
                if metrics:
                    st.markdown(f"**Embeddings:** {metrics.get('reviews_processed', 0)} reviews processed, vocab size {metrics.get('vocab_size', 0)}, dimension {metrics.get('embedding_dim', 100)}")
                try:
                    # Get vocab terms and scores
                    features = workspace.tfidf_vectorizer.get_feature_names_out()
                    tfidf_matrix = workspace.tfidf_vectorizer.transform(corpus).toarray()
                    mean_scores = np.mean(tfidf_matrix, axis=0)

                    # Sorted list of pairs
                    keyword_importance = sorted(zip(features, mean_scores), key=lambda x: x[1], reverse=True)[:15]
                    df_keywords = pd.DataFrame(keyword_importance, columns=["Keyword", "TF-IDF Weight"])

                    fig_keys = px.bar(
                        df_keywords,
                        x="TF-IDF Weight",
                        y="Keyword",
                        orientation='h',
                        color="TF-IDF Weight",
                        color_continuous_scale="RdPu"
                    )
                    chart_layout = get_chart_layout()
                    fig_keys.update_layout(**chart_layout)
                    st.plotly_chart(fig_keys, use_container_width=True)
                except Exception as tf_ex:
                    logger.error(f"Failed TF-IDF importance display: {str(tf_ex)}")
                    st.error("Could not calculate TF-IDF keyword weights.")

        with tab2:
            render_section_title("Word Co-occurrence & Embedding Projection")
            st.markdown(
                '<p style="color: #5A5A6A; font-size: 13px;">Projecting high-dimensional word vectors (SVD GloVe alternative vs local Word2Vec) into 2D space using PCA.</p>',
                unsafe_allow_html=True
            )

            emb_method = st.radio("Embedding Model:", ["GloVe-Alternative (SVD Co-occurrence)", "Word2Vec (Gensim Local)"], horizontal=True)
            method_key = "glove" if "GloVe" in emb_method else "word2vec"

            try:
                # Get vocabulary vectors
                if method_key == "glove":
                    vocab_dict = workspace.glove_alt_vectors
                else:
                    vocab_dict = {w: workspace.w2v_model.wv[w] for w in workspace.w2v_model.wv.index_to_key} if workspace.w2v_model else {}

                if len(vocab_dict) >= 5:
                    words = list(vocab_dict.keys())[:100]  # Plot top 100 words
                    vectors = np.array([vocab_dict[w] for w in words])

                    # Run PCA down to 2 components
                    pca = PCA(n_components=2, random_state=42)
                    coords = pca.fit_transform(vectors)

                    df_pca = pd.DataFrame({
                        "Word": words,
                        "Component 1": coords[:, 0],
                        "Component 2": coords[:, 1]
                    })

                    fig_pca = px.scatter(
                        df_pca,
                        x="Component 1",
                        y="Component 2",
                        text="Word",
                        size_max=60
                    )
                    fig_pca.update_traces(textposition='top center', marker=dict(color=CHART_ACCENT, size=8))
                    chart_layout = get_chart_layout()
                    fig_pca.update_layout(**chart_layout)
                    st.plotly_chart(fig_pca, use_container_width=True)
                else:
                    st.warning("Insufficient vocabulary to project embeddings. Try increasing sample size.")
            except Exception as pca_ex:
                logger.error(f"Failed to render PCA embedding projection: {str(pca_ex)}")
                st.error("Error executing PCA projection.")

            # Cosine similarity explorer
            st.markdown("")
            render_section_title("Semantic Proximity Query — Cosine Similarity")
            search_word = st.text_input("Enter a query word to inspect closest neighbours:", "product")
            if search_word:
                sims = workspace.get_most_similar(search_word, top_n=8, method=method_key)
                if sims:
                    df_sims = pd.DataFrame(sims, columns=["Similar Word", "Cosine Similarity"])
                    st.dataframe(df_sims, use_container_width=True)
                else:
                    # OOV suggestions
                    suggestions = workspace.get_oov_suggestions(search_word, n=3)
                    if suggestions:
                        st.info(f"The word '{search_word}' was not found. Did you mean: {', '.join(suggestions)}?")
                    else:
                        st.info(f"The word '{search_word}' was not found in the vocabulary and no close matches were identified.")

        with tab3:
            render_section_title("Live Text & Feedback Analyzer")
            st.markdown(
                '<p style="color: #5A5A6A; font-size: 13px;">Type a customer feedback review below to run real-time tokenizers, POS tagging, sentiment inference, and NER chunking.</p>',
                unsafe_allow_html=True
            )

            user_text = st.text_area(
                "Customer Review text:",
                "I bought this charger from Amazon in New York yesterday and it broke after two hours! Very disappointed."
            )
            # Recompute embeddings option
            if st.sidebar.checkbox("Recompute embeddings", value=False):
                if state_key in st.session_state:
                    del st.session_state[state_key]
                st.experimental_rerun()
            if st.button("🔬 Execute NLP Pipeline"):
                if user_text.strip():
                    # 1. Preprocessing & Tokens
                    tokens = preprocessor.tokenize(user_text)
                    clean_tokens = preprocessor.remove_stopwords(tokens)
                    lemmas = preprocessor.lemmatize(clean_tokens)
                    pos_tags = preprocessor.get_pos_tags(tokens)

                    # 2. Sentiment prediction
                    sent = sentiment_model.predict_sentiment(user_text)

                    # 3. Named Entity Recognition
                    entities = ner.extract_entities(user_text)

                    render_section_title("NLP Pipeline Outputs")

                    # KPIs for sentiment and length
                    col_s1, col_s2, col_s3 = st.columns(3)
                    with col_s1:
                        render_kpi_card("Predicted Sentiment", sent["label"], f"Score: {sent['score']:.4f}", "up" if sent["label"] == "Positive" else "down")
                    with col_s2:
                        render_kpi_card("Confidence Probability", f"{sent['confidence']*100:.2f}%", "Prediction Trust", "up")
                    with col_s3:
                        render_kpi_card("Review Word Count", f"{len(user_text.split())} words", "Raw Input Length", "up")

                    # Details
                    render_section_title("POS Tagging & Preprocessing")
                    st.write("**Tokens**: ", tokens)
                    st.write("**Clean Lemmas**: ", lemmas)

                    # Beautiful POS visualizer — light theme
                    st.markdown("**Part-Of-Speech Tagging Output**:")
                    pos_html = "".join([f'<span style="background-color: #FFF0F1; border: 1px solid #F5C6CB; border-radius: 6px; padding: 3px 8px; margin: 3px; display: inline-block; font-size:13px; color:#1A1A2E;">{t} <sub style="color:#E8364F; font-size:9px;">{tag}</sub></span>' for t, tag in pos_tags])
                    st.markdown(f'<div style="line-height:2.2;">{pos_html}</div>', unsafe_allow_html=True)

                    # Entities
                    st.markdown("")
                    render_section_title("Named Entities Extracted")
                    if entities:
                        df_ent = pd.DataFrame(entities)
                        st.dataframe(df_ent, use_container_width=True)
                    else:
                        st.info("No named entities (Persons, Places, Organizations) were extracted from the input text.")
                else:
                    st.warning("Please type a valid text review first.")

    except Exception as e:
        logger.error(f"Global NLP rendering failed: {str(e)}")
        st.error(f"Failed to load Sentiment Feedback Engine page: {str(e)}")
