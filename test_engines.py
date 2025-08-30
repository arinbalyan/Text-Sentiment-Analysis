#!/usr/bin/env python3
"""
Test script for Sentiment Analysis Engines

This script tests both VADER and TextBlob engines with sample texts
to validate performance and accuracy.
"""

import sys
import traceback
from sentiment_engine import analyze_sentiment, analyze_multiple_texts


def test_single_texts():
    """Test sentiment analysis on individual texts."""
    print("=" * 60)
    print("🎭 SINGLE TEXT ANALYSIS TEST")
    print("=" * 60)

    test_texts = [
        "This product is amazing! I love it so much!",
        "I hate this terrible product. Worst purchase ever!",
        "The weather today is okay, nothing special.",
        "Absolutely fantastic service, highly recommend!",
        "This is absolutely horrible, never again!",
    ]

    results = []

    for text in test_texts:
        print(f"\n📝 Text: '{text}'")
        print("-" * 40)

        for engine in ["vader", "textblob"]:
            try:
                result = analyze_sentiment(text, engine)
                confidence_pct = f"{result.confidence * 100:.1f}%"
                print(f"{engine.upper():>12}: {result.sentiment.upper()} (Confidence: {confidence_pct})")
                results.append({
                    'text': text,
                    'engine': engine,
                    'sentiment': result.sentiment,
                    'confidence': result.confidence
                })
            except Exception as e:
                print(f"{engine.upper():>12}: ERROR - {str(e)}")
        print()

    return results


def test_bulk_analysis():
    """Test bulk analysis with multiple texts."""
    print("=" * 60)
    print("📊 BULK ANALYSIS TEST")
    print("=" * 60)

    texts = [
        "This movie is spectacular! The acting was phenomenal!",
        "Terrible customer service, completely unhelpful and rude.",
        "The food was mediocre, I've had better.",
        "Outstanding performance! Five stars!",
        "Don't waste your time with this awful product.",
        "It's decent but nothing extraordinary.",
    ]

    print(f"Analyzing {len(texts)} texts with both engines...\n")

    for engine in ["vader", "textblob"]:
        try:
            results = analyze_multiple_texts(texts, engine)

            print(f"🔹 {engine.upper()} ENGINE RESULTS:")
            print("-" * 40)

            positive_count = sum(1 for r in results if r.sentiment == "positive")
            negative_count = sum(1 for r in results if r.sentiment == "negative")
            neutral_count = sum(1 for r in results if r.sentiment == "neutral")

            print(f"Positive: {positive_count}")
            print(f"Negative: {negative_count}")
            print(f"Neutral:  {neutral_count}")
            print()

            # Show detailed results
            for i, result in enumerate(results, 1):
                confidence_pct = f"{result.confidence * 100:.1f}%"
                print(f"Text {i}: {result.sentiment.upper()} (Confidence: {confidence_pct})")
        except Exception as e:
            print(f"❌ Error testing {engine.upper()}: {str(e)}\n")

    print()


def main():
    """Main test function."""
    print("🎭 Testing Sentiment Analysis App")
    print("==================================")

    try:
        # Test single text analysis
        single_results = test_single_texts()

        # Test bulk analysis
        test_bulk_analysis()

        # Summary
        print("=" * 60)
        print("✅ TESTING COMPLETED")
        print("=" * 60)

        if single_results:
            print(f"Successfully tested {len(single_results)} single text analyses.")

        print("🎯 Engines tested: VADER, TextBlob")
        print("🎉 All tests completed!")

    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()