from flask import Flask, request, jsonify
import nltk
from sentiment_engine import analyze_sentiment, SentimentResult

# Download NLTK data during cold start
nltk.download('vader_lexicon')

app = Flask(__name__)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    API endpoint for sentiment analysis
    """
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing text field'}), 400

        text = data['text'].strip()
        engine = data.get('engine', 'vader')

        if not text:
            return jsonify({'error': 'Text cannot be empty'}), 400

        result = analyze_sentiment(text, engine)

        return jsonify({
            'sentiment': result.sentiment,
            'confidence': result.confidence,
            'engine': result.engine.value,
            'scores': result.raw_scores,
            'emoji': result.emoji
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/')
def index():
    """
    Simple home page explaining the API
    """
    return """
    <h1>🎭 Sentiment Analysis API</h1>
    <h3>Deployed on Vercel</h3>
    <p><strong>Endpoint:</strong> POST /api/analyze</p>
    <p><strong>Payload:</strong> {"text": "your text here", "engine": "vader"}</p>
    <p><strong>Engines:</strong> vader, textblob</p>
    """, 200

if __name__ == '__main__':
    app.run(debug=True)