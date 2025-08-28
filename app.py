"""
Sentiment Analysis App - Streamlit Interface

A web application for sentiment analysis using NLTK VADER and TextBlob engines.
Provides real-time sentiment analysis with visual feedback and confidence scores.
"""

import streamlit as st
import pandas as pd
import io
from typing import List

from sentiment_engine import analyze_sentiment, analyze_multiple_texts, SentimentResult


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="🎭 Sentiment Analyzer",
        page_icon="🎭",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Title and description
    st.title("🎭 Sentiment Analysis App")
    st.markdown("*Analyze text sentiment using VADER and TextBlob engines*")

    # Create two columns for better layout
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📝 Text Input")

        # Text input area
        user_text = st.text_area(
            "Enter your text for sentiment analysis:",
            placeholder="Type or paste your text here (review, tweet, comment, etc.)",
            height=120,
            help="Enter text in any language. Both VADER and TextBlob work well with various types of content."
        )

        # Engine selection
        selected_engine = st.selectbox(
            "Choose Sentiment Engine:",
            options=["vader", "textblob"],
            format_func=lambda x: "NLTK VADER" if x == "vader" else "TextBlob",
            help="VADER is optimized for social media text. TextBlob is simpler and works well for general content."
        )

        # Analyze button
        analyze_button = st.button(
            "🔍 Analyze Sentiment",
            type="primary",
            use_container_width=True,
            disabled=len(user_text.strip()) == 0
        )

        # Clear button
        col_clear, _ = st.columns([1, 3])
        with col_clear:
            clear_button = st.button("🗑️ Clear All")

    # File upload section (CSV support)
    st.subheader("📁 Bulk Analysis (CSV Upload)")
    uploaded_file = st.file_uploader(
        "Upload a CSV file with text data",
        type=['csv'],
        help="CSV should have a column with text data. First column will be used for analysis."
    )

    # Process uploaded file
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! Found {len(df)} rows.")

            # Let user select which column contains the text
            text_columns = [col for col in df.columns if df[col].dtype == 'object']
            if text_columns:
                selected_column = st.selectbox(
                    "Select text column:",
                    text_columns,
                    help="Choose the column containing the text data to analyze"
                )

                if st.button("🔍 Analyze All Texts in CSV", type="secondary"):
                    with st.spinner("Analyzing sentiment for all texts..."):
                        # Analyze all texts
                        texts_to_analyze = df[selected_column].fillna("").astype(str).tolist()
                        results = analyze_multiple_texts(texts_to_analyze, selected_engine)

                        # Create summary DataFrame
                        summary_df = create_sentiment_summary_dataframe(df, results, selected_column)

                        st.subheader("📊 Analysis Results")
                        st.dataframe(summary_df, use_container_width=True)

                        # Display sentiment distribution
                        display_sentiment_distribution(results)
            else:
                st.warning("⚠️ No suitable text columns found in the CSV file.")

        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")

    # Process single text analysis
    if analyze_button and user_text.strip():
        try:
            with st.spinner("Analyzing sentiment..."):
                result = analyze_sentiment(user_text.strip(), selected_engine)

            with col2:
                st.subheader("🔍 Results")

                # Display sentiment result card
                display_sentiment_card(result)

                st.markdown("---")

                # Display confidence and raw scores
                st.subheader("📈 Detailed Analysis")

                # Confidence score
                confidence_percent = f"{result.confidence * 100:.1f}%"
                st.metric("Confidence Score", confidence_percent)

                # Raw scores in collapsible section
                with st.expander("🔢 Raw Scores", expanded=False):
                    if selected_engine == "vader":
                        display_vader_scores(result.raw_scores)
                    else:  # textblob
                        display_textblob_scores(result.raw_scores)

        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")

    # Clear all data
    if clear_button:
        st.rerun()

    # Footer
    display_footer()


def display_sentiment_card(result: SentimentResult):
    """Display sentiment result with visual enhancements."""
    color = result.get_display_color()
    emoji = result.emoji

    # Create card-like display
    st.markdown(f"""
    <div style="padding: 20px; border-radius: 10px; border: 2px solid {get_border_color(color)}; background-color: {get_bg_color(color)}; text-align: center;">
        <h2 style="color: {color}; margin: 0; font-size: 2.5em;">{emoji}</h2>
        <h3 style="color: {color}; margin: 5px 0;">{result.sentiment.capitalize()}</h3>
        <p style="margin: 5px 0; font-size: 1.1em;">Sentiment Engine: {result.engine.value.title()}</p>
    </div>
    """, unsafe_allow_html=True)

    # Additional sentiment info
    st.markdown(f"<h4 style='text-align: center; color: {color};'>Sentiment: {result.sentiment.upper()}</h4>", unsafe_allow_html=True)


def display_vader_scores(scores: dict):
    """Display VADER raw scores."""
    st.markdown("**VADER Scores:**")
    cols = st.columns(4)

    with cols[0]:
        st.metric("Negative", f"{scores['neg']:.3f}")
    with cols[1]:
        st.metric("Neutral", f"{scores['neu']:.3f}")
    with cols[2]:
        st.metric("Positive", f"{scores['pos']:.3f}")
    with cols[3]:
        st.metric("Compound", f"{scores['compound']:.3f}")

    # Compound score interpretation
    compound = scores['compound']
    if compound >= 0.05:
        interpretation = "Positive"
    elif compound <= -0.05:
        interpretation = "Negative"
    else:
        interpretation = "Neutral"

    st.markdown(f"**Compound Score Interpretation:** {interpretation}")


def display_textblob_scores(scores: dict):
    """Display TextBlob raw scores."""
    st.markdown("**TextBlob Scores:**")
    cols = st.columns(2)

    with cols[0]:
        st.metric("Polarity", f"{scores['polarity']:.3f}", help="-1 (negative) to +1 (positive)")
    with cols[1]:
        st.metric("Subjectivity", f"{scores['subjectivity']:.3f}", help="0 (objective) to 1 (subjective)")

    # Polarity interpretation
    polarity = scores['polarity']
    if polarity > 0:
        interpretation = "Positive"
    elif polarity < 0:
        interpretation = "Negative"
    else:
        interpretation = "Neutral"

    st.markdown(f"**Polarity Interpretation:** {interpretation}")


def create_sentiment_summary_dataframe(original_df: pd.DataFrame, results: List[SentimentResult], text_column: str) -> pd.DataFrame:
    """Create a summary DataFrame with original data and sentiment analysis results."""
    summary_data = {
        'Original_Text': original_df[text_column].tolist(),
        'Sentiment': [result.sentiment.capitalize() for result in results],
        'Confidence': [result.confidence for result in results],
        'Engine': [result.engine.value.title() for result in results]
    }

    return pd.DataFrame(summary_data)


def display_sentiment_distribution(results: List[SentimentResult]):
    """Display sentiment distribution chart."""
    if not results:
        return

    st.subheader("📊 Sentiment Distribution")

    # Count sentiments
    sentiment_counts = {}
    for result in results:
        sentiment = result.sentiment
        sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1

    # Create pie chart data
    sentiments = list(sentiment_counts.keys())
    counts = list(sentiment_counts.values())

    # Display as a table for now (could be enhanced with charts library)
    dist_df = pd.DataFrame({
        'Sentiment': [s.capitalize() for s in sentiments],
        'Count': counts,
        'Percentage': [f"{c/len(results)*100:.1f}%" for c in counts]
    })

    st.table(dist_df.set_index('Sentiment'))


def get_border_color(color: str) -> str:
    """Get border color based on main color."""
    return color  # Could add variations if needed


def get_bg_color(color: str) -> str:
    """Get background color with transparency."""
    color_map = {
        "green": "#e8f5e8",  # Light green
        "red": "#ffe6e6",    # Light red
        "gray": "#f5f5f5"    # Light gray
    }
    return color_map.get(color, "#ffffff")


def display_footer():
    """Display application footer."""
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>🎭 <strong>Sentiment Analysis App</strong> | Built with Streamlit, NLTK VADER & TextBlob</p>
        <p>Analyze sentiment from tweets, reviews, comments, and more!</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()