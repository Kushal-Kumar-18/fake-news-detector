from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import hstack
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize, sent_tokenize
import os
import warnings
from datetime import datetime
import logging
from textstat import flesch_reading_ease, flesch_kincaid_grade
from collections import Counter
import string
import joblib
import time

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Download NLTK resources
nltk_downloads = ['stopwords', 'wordnet', 'omw-1.4', 'punkt', 'vader_lexicon']
for resource in nltk_downloads:
    try:
        nltk.download(resource, quiet=True)
    except:
        pass

try:
    stop_words = set(stopwords.words('english'))
except:
    stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])

app = Flask(__name__)

class AdvancedFakeNewsDetector:
    def __init__(self):
        # Initialize text processing tools
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        # Add this line in the __init__ method of AdvancedFakeNewsDetector class
        self.original_df = None  # Will store original dataset structure for random news
        
        # Feature extractors
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            stop_words='english',
            sublinear_tf=True,
            use_idf=True,
            analyzer='word',
            token_pattern=r'\b[a-zA-Z]{2,}\b'
        )
        
        self.count_vectorizer = CountVectorizer(
            max_features=8000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9,
            stop_words='english',
            analyzer='word',
            token_pattern=r'\b[a-zA-Z]{2,}\b'
        )
        
        # Model ensemble
        self.ensemble_model = None
        self.feature_scaler = MinMaxScaler()
        self.is_trained = False
        
        # File paths
        self.model_dir = 'models'
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.ensemble_path = os.path.join(self.model_dir, 'ensemble_model.pkl')
        self.tfidf_path = os.path.join(self.model_dir, 'tfidf_vectorizer.pkl')
        self.count_path = os.path.join(self.model_dir, 'count_vectorizer.pkl')
        self.scaler_path = os.path.join(self.model_dir, 'feature_scaler.pkl')
        self.stats_path = os.path.join(self.model_dir, 'model_stats.pkl')
        self.model_lock_path = os.path.join(self.model_dir, 'model.lock')
        
        # Model performance tracking
        self.model_stats = {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0,
            'roc_auc': 0.0,
            'training_time': '',
            'total_samples': 0,
            'feature_count': 0,
            'fake_samples': 0,
            'real_samples': 0
        }

    def cleanup_corrupted_models(self):
        """Remove corrupted or incomplete model files"""
        try:
            model_files = [
                self.ensemble_path, self.tfidf_path, self.count_path, 
                self.scaler_path, self.stats_path, self.model_lock_path
            ]
            
            for file_path in model_files:
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                        logger.info(f"Removed potentially corrupted file: {file_path}")
                    except Exception as e:
                        logger.warning(f"Could not remove {file_path}: {e}")
            
            logger.info("Model cleanup completed")
        except Exception as e:
            logger.error(f"Error during model cleanup: {e}")

    def validate_model_files(self):
        """Validate that all model files exist and are not corrupted"""
        required_files = [self.ensemble_path, self.tfidf_path, self.count_path, self.scaler_path]
        
        # Check if all files exist
        if not all(os.path.exists(f) for f in required_files):
            return False
        
        # Check if model lock file exists (indicates complete training)
        if not os.path.exists(self.model_lock_path):
            return False
        
        # Quick validation - try to load file headers
        try:
            for file_path in required_files:
                if os.path.getsize(file_path) == 0:  # Empty file
                    return False
                
                # Try to open and read first few bytes
                with open(file_path, 'rb') as f:
                    header = f.read(10)
                    if len(header) == 0:
                        return False
            
            return True
        except Exception as e:
            logger.warning(f"Model validation failed: {e}")
            return False

    def extract_linguistic_features(self, text):
        """Extract comprehensive linguistic and stylistic features"""
        if pd.isna(text) or not text.strip():
            return np.zeros(25)
        
        text = str(text)
        features = []
        
        try:
            # Basic text statistics
            char_count = len(text)
            word_count = len(text.split())
            sent_count = len(sent_tokenize(text))
            
            features.extend([
                char_count,
                word_count,
                sent_count,
                char_count / max(word_count, 1),  # Avg chars per word
                word_count / max(sent_count, 1)   # Avg words per sentence
            ])
            
            # Punctuation features
            features.extend([
                text.count('!'),
                text.count('?'),
                text.count('.'),
                text.count(','),
                text.count(';')
            ])
            
            # Capitalization features
            total_letters = sum(1 for c in text if c.isalpha())
            if total_letters > 0:
                features.extend([
                    sum(1 for c in text if c.isupper()) / total_letters,  # Uppercase ratio
                    sum(1 for word in text.split() if word.isupper()) / max(word_count, 1)  # All-caps words ratio
                ])
            else:
                features.extend([0, 0])
            
            # Readability scores
            try:
                features.extend([
                    flesch_reading_ease(text),
                    flesch_kincaid_grade(text)
                ])
            except:
                features.extend([0, 0])
            
            # Emotional and sensational language indicators
            sensational_words = ['breaking', 'urgent', 'shocking', 'exclusive', 'incredible', 
                               'unbelievable', 'amazing', 'devastating', 'bombshell', 'leaked']
            emotional_words = ['hate', 'love', 'angry', 'furious', 'outraged', 'disgusted', 
                             'thrilled', 'ecstatic', 'heartbreaking', 'terrifying']
            
            text_lower = text.lower()
            features.extend([
                sum(text_lower.count(word) for word in sensational_words),
                sum(text_lower.count(word) for word in emotional_words)
            ])
            
            # Superlatives and extremes
            superlatives = ['best', 'worst', 'most', 'least', 'greatest', 'biggest', 'smallest', 
                          'highest', 'lowest', 'first', 'last', 'only', 'never', 'always']
            features.append(sum(text_lower.count(word) for word in superlatives))
            
            # Numbers and percentages
            numbers = re.findall(r'\d+', text)
            percentages = re.findall(r'\d+%', text)
            features.extend([
                len(numbers),
                len(percentages),
                len(numbers) / max(word_count, 1)  # Number density
            ])
            
            # Quote and citation indicators
            features.extend([
                text.count('"'),
                text.count("'"),
                len(re.findall(r'according to|sources say|reports indicate|officials said', text_lower))
            ])
            
            # Social media and internet slang
            internet_words = ['lol', 'omg', 'wtf', 'tbh', 'imo', 'fyi', 'btw']
            features.append(sum(text_lower.count(word) for word in internet_words))
            
        except Exception as e:
            logger.warning(f"Feature extraction error: {e}")
            features = [0] * 25
        
        # Ensure we have exactly 25 features
        while len(features) < 25:
            features.append(0)
        
        return np.array(features[:25])

    def preprocess_text(self, text):
        """Advanced text preprocessing pipeline"""
        if pd.isna(text) or not text:
            return ""
        
        text = str(text).lower()
        
        # Remove URLs, emails, and social media handles
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Expand contractions
        contractions = {
            "won't": "will not", "can't": "cannot", "n't": " not",
            "'re": " are", "'ve": " have", "'ll": " will", "'d": " would",
            "'m": " am", "it's": "it is", "that's": "that is"
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        # Remove extra whitespace and normalize
        text = ' '.join(text.split())
        
        # Tokenize and process
        words = word_tokenize(text)
        processed_words = []
        
        for word in words:
            if (word not in stop_words and 
                word not in string.punctuation and 
                len(word) > 2 and 
                word.isalpha()):
                # Apply lemmatization
                lemmatized = self.lemmatizer.lemmatize(word)
                processed_words.append(lemmatized)
        
        return ' '.join(processed_words)

    def load_dataset(self):
        """Load and prepare the fake news dataset"""
        logger.info("Loading dataset...")
    
        # Try to load the dataset
        dataset_path = 'data/fake_news.csv'
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset file {dataset_path} not found. Please ensure the CSV file is in the right directory.")
    
        try:
            df = pd.read_csv(dataset_path, encoding='latin-1')
            logger.info(f"Dataset loaded successfully with shape: {df.shape}")
        
            # Display dataset info
            logger.info(f"Columns: {list(df.columns)}")
        
            # Clean and prepare the dataset
            text_data = []
            labels = []
        
            for idx, row in df.iterrows():
                # Get title and text
                title = str(row.get('title', '')).strip() if pd.notna(row.get('title')) else ''
                text = str(row.get('text', '')).strip() if pd.notna(row.get('text')) else ''
            
                # Combine title and text for analysis (if both exist)
                if title and text:
                    combined_text = f"{title}. {text}".strip()
                elif title:
                    combined_text = title
                elif text:
                    combined_text = text
                else:
                    continue  # Skip empty rows
                
                # Get label
                label = row.get('label')
                if pd.notna(label) and len(combined_text) > 50:
                    text_data.append(combined_text)
                    labels.append(int(label))
        
            # Create clean dataset
            clean_df = pd.DataFrame({
                'text': text_data,
                'label': labels
            })
        
            # For the random news endpoints, we also need the original structure
            # So let's keep the original dataframe structure but clean it
            original_clean = df.copy()
            original_clean = original_clean.dropna(subset=['text', 'label'])
            original_clean = original_clean[original_clean['text'].str.len() > 50]
            original_clean['title'] = original_clean['title'].fillna('')
        
            # Remove duplicates and very short articles
            clean_df = clean_df.drop_duplicates(subset=['text'])
            clean_df = clean_df[clean_df['text'].str.len() > 100]
        
            logger.info(f"Clean dataset shape: {clean_df.shape}")
            logger.info(f"Label distribution: {clean_df['label'].value_counts().to_dict()}")
        
            # Store the original clean version for random news endpoints
            self.original_df = original_clean
        
            return clean_df
        
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise

    def train_model(self):
        """Train the advanced ensemble model with robust error handling"""
        logger.info("Starting model training...")
        start_time = datetime.now()
        
        try:
            # Load dataset
            df = self.load_dataset()
            
            # Update stats
            self.model_stats['total_samples'] = len(df)
            self.model_stats['fake_samples'] = sum(df['label'] == 0)
            self.model_stats['real_samples'] = sum(df['label'] == 1)
            
            # Preprocess text
            logger.info("Preprocessing text data...")
            df['processed_text'] = df['text'].apply(self.preprocess_text)
            df = df[df['processed_text'].str.len() > 20]
            
            X_text = df['processed_text']
            X_original = df['text']
            y = df['label']
            
            # Extract linguistic features
            logger.info("Extracting linguistic features...")
            linguistic_features = np.array([self.extract_linguistic_features(text) for text in X_original])
            
            # Split data
            X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
                X_text, linguistic_features, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Vectorize text
            logger.info("Vectorizing text features...")
            X_tfidf_train = self.tfidf_vectorizer.fit_transform(X_text_train)
            X_tfidf_test = self.tfidf_vectorizer.transform(X_text_test)
            
            X_count_train = self.count_vectorizer.fit_transform(X_text_train)
            X_count_test = self.count_vectorizer.transform(X_text_test)
            
            # Scale linguistic features
            X_feat_train_scaled = self.feature_scaler.fit_transform(X_feat_train)
            X_feat_test_scaled = self.feature_scaler.transform(X_feat_test)
            
            # Combine all features
            X_train_combined = hstack([X_tfidf_train, X_count_train, X_feat_train_scaled])
            X_test_combined = hstack([X_tfidf_test, X_count_test, X_feat_test_scaled])
            
            logger.info(f"Combined feature matrix shape: {X_train_combined.shape}")
            
            # Create ensemble model
            logger.info("Training ensemble model...")
            
            models = [
                ('logistic', LogisticRegression(max_iter=1000, class_weight='balanced', C=1.0, random_state=42)),
                ('random_forest', RandomForestClassifier(n_estimators=100, class_weight='balanced', 
                                                       max_depth=15, random_state=42, n_jobs=-1)),
                ('gradient_boost', GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, 
                                                            max_depth=6, random_state=42)),
                ('naive_bayes', MultinomialNB(alpha=0.1)),
                ('svm', SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42))
            ]
            
            # Create voting classifier
            self.ensemble_model = VotingClassifier(
                estimators=models,
                voting='soft',
                n_jobs=-1
            )
            
            # Train the ensemble
            self.ensemble_model.fit(X_train_combined, y_train)
            
            # Evaluate model
            logger.info("Evaluating model performance...")
            y_pred = self.ensemble_model.predict(X_test_combined)
            y_pred_proba = self.ensemble_model.predict_proba(X_test_combined)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            # Generate detailed report
            report = classification_report(y_test, y_pred, target_names=['Fake', 'Real'], output_dict=True)
            
            # Update model stats
            self.model_stats.update({
                'accuracy': accuracy,
                'precision': report['weighted avg']['precision'],
                'recall': report['weighted avg']['recall'],
                'f1_score': report['weighted avg']['f1-score'],
                'roc_auc': roc_auc,
                'training_time': str(datetime.now() - start_time),
                'feature_count': X_train_combined.shape[1]
            })
            
            logger.info(f"Model Performance:")
            logger.info(f"Accuracy: {accuracy:.4f}")
            logger.info(f"Precision: {report['weighted avg']['precision']:.4f}")
            logger.info(f"Recall: {report['weighted avg']['recall']:.4f}")
            logger.info(f"F1-Score: {report['weighted avg']['f1-score']:.4f}")
            logger.info(f"ROC AUC: {roc_auc:.4f}")
            
            # Save model
            if self.save_model():
                self.is_trained = True
                logger.info("Model training completed successfully!")
                return accuracy
            else:
                raise Exception("Failed to save model")
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
            # Clean up any partially created files
            self.cleanup_corrupted_models()
            raise

    def predict(self, text, title=""):
        """Make prediction with detailed analysis"""
        if not self.is_trained:
            if not self.load_model():
                logger.info("No trained model found. Training new model...")
                self.train_model()
        
        # Combine title and text
        combined_text = f"{title} {text}".strip()
        
        if not combined_text or len(combined_text) < 20:
            return "real", 0.5, "Insufficient content for reliable analysis. Please provide more text."
        
        try:
            # Preprocess text
            processed_text = self.preprocess_text(combined_text)
            
            if len(processed_text) < 10:
                return "real", 0.6, "Text appears to be mostly common words or short phrases."
            
            # Extract features
            tfidf_features = self.tfidf_vectorizer.transform([processed_text])
            count_features = self.count_vectorizer.transform([processed_text])
            linguistic_features = self.extract_linguistic_features(combined_text).reshape(1, -1)
            linguistic_features_scaled = self.feature_scaler.transform(linguistic_features)
            
            # Combine features
            combined_features = hstack([tfidf_features, count_features, linguistic_features_scaled])
            
            # Predict
            prediction_proba = self.ensemble_model.predict_proba(combined_features)[0]
            prediction = self.ensemble_model.predict(combined_features)[0]
            
            fake_prob = prediction_proba[0]
            real_prob = prediction_proba[1]
            
            prediction_label = "fake" if prediction == 0 else "real"
            confidence = max(fake_prob, real_prob)
            
            # Generate explanation
            explanation = self.generate_explanation(
                combined_text, prediction_label, confidence, fake_prob, real_prob, linguistic_features[0]
            )
            
            return prediction_label, confidence, explanation
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return "real", 0.5, f"Error during analysis: {str(e)}. Please try again."

    def generate_explanation(self, text, prediction, confidence, fake_prob, real_prob, features):
        """Generate detailed explanation of the prediction"""
        explanation_parts = []
        
        # Confidence assessment
        if confidence > 0.9:
            certainty = "very high confidence"
        elif confidence > 0.8:
            certainty = "high confidence"
        elif confidence > 0.7:
            certainty = "moderate confidence"
        elif confidence > 0.6:
            certainty = "moderate-low confidence"
        else:
            certainty = "low confidence"
        
        explanation_parts.append(
            f"The model classifies this as {prediction.upper()} news with {certainty} "
            f"({confidence:.1%}). Probability breakdown: {fake_prob:.1%} fake, {real_prob:.1%} real."
        )
        
        # Analyze linguistic features
        word_count = int(features[1])
        sent_count = int(features[2])
        exclamation_count = int(features[5])
        question_count = int(features[6])
        caps_ratio = features[10]
        sensational_count = int(features[15])
        emotional_count = int(features[16])
        
        # Content analysis
        content_indicators = []
        if word_count < 100:
            content_indicators.append("relatively short article")
        elif word_count > 1000:
            content_indicators.append("comprehensive article length")
        
        if exclamation_count > 3:
            content_indicators.append("high use of exclamation points")
        if question_count > 2:
            content_indicators.append("frequent questioning")
        if caps_ratio > 0.1:
            content_indicators.append("excessive capitalization")
        if sensational_count > 2:
            content_indicators.append("sensational language detected")
        if emotional_count > 1:
            content_indicators.append("emotional language present")
        
        if content_indicators:
            explanation_parts.append(f"Key indicators: {', '.join(content_indicators)}.")
        
        # Prediction rationale
        if prediction == "fake":
            explanation_parts.append(
                "The model identified patterns commonly associated with misinformation, "
                "including linguistic style, emotional manipulation, and structural characteristics."
            )
        else:
            explanation_parts.append(
                "The text shows characteristics of legitimate journalism, including "
                "balanced language, proper structure, and credible presentation."
            )
        
        return " ".join(explanation_parts)

    def save_model(self):
        """Save all model components with robust error handling"""
        try:
            logger.info("Saving model components...")
            
            # Save each component with individual error handling
            try:
                joblib.dump(self.ensemble_model, self.ensemble_path)
                logger.info("✓ Ensemble model saved")
            except Exception as e:
                logger.error(f"Failed to save ensemble model: {e}")
                return False
            
            try:
                joblib.dump(self.tfidf_vectorizer, self.tfidf_path)
                logger.info("✓ TF-IDF vectorizer saved")
            except Exception as e:
                logger.error(f"Failed to save TF-IDF vectorizer: {e}")
                return False
            
            try:
                joblib.dump(self.count_vectorizer, self.count_path)
                logger.info("✓ Count vectorizer saved")
            except Exception as e:
                logger.error(f"Failed to save count vectorizer: {e}")
                return False
            
            try:
                joblib.dump(self.feature_scaler, self.scaler_path)
                logger.info("✓ Feature scaler saved")
            except Exception as e:
                logger.error(f"Failed to save feature scaler: {e}")
                return False
            
            try:
                with open(self.stats_path, 'wb') as f:
                    pickle.dump(self.model_stats, f)
                logger.info("✓ Model stats saved")
            except Exception as e:
                logger.error(f"Failed to save model stats: {e}")
                return False
            
            # Create lock file to indicate successful training
            try:
                with open(self.model_lock_path, 'w') as f:
                    f.write(f"Model trained successfully at {datetime.now().isoformat()}\n")
                    f.write(f"Accuracy: {self.model_stats.get('accuracy', 'Unknown')}\n")
                logger.info("✓ Model lock file created")
            except Exception as e:
                logger.error(f"Failed to create lock file: {e}")
                return False
            
            logger.info("All model components saved successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            # Clean up any partially saved files
            self.cleanup_corrupted_models()
            return False

    def load_model(self):
        """Load pre-trained model with robust error handling and validation"""
        try:
            logger.info("Checking for existing trained model...")
            
            # First validate that all required files exist and are valid
            if not self.validate_model_files():
                logger.info("Model validation failed. Model files are missing or corrupted.")
                return False
            
            logger.info("Model files validated. Loading model components...")
            
            # Load each component with timeout and error handling
            try:
                logger.info("Loading ensemble model...")
                self.ensemble_model = joblib.load(self.ensemble_path)
                logger.info("✓ Ensemble model loaded")
            except Exception as e:
                logger.error(f"Failed to load ensemble model: {e}")
                self.cleanup_corrupted_models()
                return False
            
            try:
                logger.info("Loading TF-IDF vectorizer...")
                self.tfidf_vectorizer = joblib.load(self.tfidf_path)
                logger.info("✓ TF-IDF vectorizer loaded")
            except Exception as e:
                logger.error(f"Failed to load TF-IDF vectorizer: {e}")
                self.cleanup_corrupted_models()
                return False
            
            try:
                logger.info("Loading count vectorizer...")
                self.count_vectorizer = joblib.load(self.count_path)
                logger.info("✓ Count vectorizer loaded")
            except Exception as e:
                logger.error(f"Failed to load count vectorizer: {e}")
                self.cleanup_corrupted_models()
                return False
            
            try:
                logger.info("Loading feature scaler...")
                self.feature_scaler = joblib.load(self.scaler_path)
                logger.info("✓ Feature scaler loaded")
            except Exception as e:
                logger.error(f"Failed to load feature scaler: {e}")
                self.cleanup_corrupted_models()
                return False
            
            # Load stats (optional)
            try:
                if os.path.exists(self.stats_path):
                    with open(self.stats_path, 'rb') as f:
                        self.model_stats = pickle.load(f)
                    logger.info("✓ Model stats loaded")
            except Exception as e:
                logger.warning(f"Could not load model stats: {e}")
                # Continue anyway, stats are not critical
            
            self.is_trained = True
            logger.info("🎉 Pre-trained model loaded successfully!")
            logger.info(f"Model accuracy: {self.model_stats.get('accuracy', 'Unknown')}")
            logger.info(f"Total samples trained on: {self.model_stats.get('total_samples', 'Unknown')}")
            
            return True
            
        except Exception as e:
            logger.error(f"Critical error loading model: {e}")
            self.cleanup_corrupted_models()
            return False

# Initialize detector
detector = AdvancedFakeNewsDetector()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json
        title = data.get('title', '').strip()
        text = data.get('text', '').strip()
        
        if not text or len(text) < 20:
            return jsonify({'error': 'Please provide sufficient article text for analysis (minimum 20 characters)'})
        
        # Get prediction
        prediction, confidence, explanation = detector.predict(text, title)
        
        # Calculate additional metrics
        word_count = len(text.split())
        char_count = len(text)
        sentence_count = len([s for s in text.split('.') if s.strip()])
        
        return jsonify({
            'prediction': prediction,
            'confidence': float(confidence),
            'explanation': explanation,
            'text_preview': text[:300] + '...' if len(text) > 300 else text,
            'word_count': word_count,
            'char_count': char_count,
            'sentence_count': sentence_count,
            'has_title': bool(title),
            'analysis_timestamp': datetime.now().isoformat(),
            'model_stats': detector.model_stats
        })
        
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        return jsonify({'error': f'Analysis failed: {str(e)}'})

@app.route('/train', methods=['POST'])
def train_model():
    try:
        logger.info("Starting model training...")
        accuracy = detector.train_model()
        
        return jsonify({
            'message': 'Model trained successfully',
            'accuracy': float(accuracy),
            'stats': detector.model_stats,
            'status': 'success'
        })
    except Exception as e:
        logger.error(f"Training error: {e}")
        return jsonify({
            'error': f'Training failed: {str(e)}',
            'status': 'error'
        })

@app.route('/model-status')
def model_status():
    return jsonify({
        'is_trained': detector.is_trained,
        'model_exists': os.path.exists(detector.ensemble_path),
        'stats': detector.model_stats,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector.is_trained,
        'timestamp': datetime.now().isoformat()
    })

from flask import jsonify
import pandas as pd

@app.route('/random-news', methods=['GET'])
def random_news():
    try:
        # Load dataset to ensure we have the original_df
        if not hasattr(detector, 'original_df') or detector.original_df is None:
            detector.load_dataset()
        
        df = detector.original_df
        if df.empty:
            return jsonify({'error': 'Dataset is empty'}), 404
        
        row = df.sample(1).iloc[0]
        
        # Get title and text directly from dataset columns
        title = str(row.get('title', '')).strip()
        text = str(row.get('text', '')).strip()
        
        # Fallback if title is empty
        if not title or title.lower() in ['nan', 'none', '']:
            # Extract title from first sentence of text
            sentences = text.split('.')
            if len(sentences) > 1 and len(sentences[0]) < 150:
                title = sentences[0].strip()
            else:
                title = text[:100].strip() + "..." if len(text) > 100 else text[:100]
        
        return jsonify({
            'title': title,
            'text': text,
            'label': 'real' if row['label'] == 1 else 'fake'
        })
    except Exception as e:
        logger.error(f"Error in random_news: {e}")
        return jsonify({'error': f'Failed to fetch random news: {str(e)}'}), 500


@app.route('/random-news/real', methods=['GET'])
def random_real_news():
    try:
        # Load dataset to ensure we have the original_df
        if not hasattr(detector, 'original_df') or detector.original_df is None:
            detector.load_dataset()
        
        df = detector.original_df
        real_news = df[df['label'] == 1]
        if real_news.empty:
            return jsonify({'error': 'No real news available in dataset'}), 404
        
        row = real_news.sample(1).iloc[0]
        
        # Get title and text directly from dataset columns
        title = str(row.get('title', '')).strip()
        text = str(row.get('text', '')).strip()
        
        # Fallback if title is empty
        if not title or title.lower() in ['nan', 'none', '']:
            # Extract title from first sentence of text
            sentences = text.split('.')
            if len(sentences) > 1 and len(sentences[0]) < 150:
                title = sentences[0].strip()
            else:
                title = text[:100].strip() + "..." if len(text) > 100 else text[:100]
        
        return jsonify({
            'title': title,
            'text': text,  
            'label': 'real'
        })
    except Exception as e:
        logger.error(f"Error in random_real_news: {e}")
        return jsonify({'error': f'Failed to fetch real news: {str(e)}'}), 500


@app.route('/random-news/fake', methods=['GET'])
def random_fake_news():
    try:
        # Load dataset to ensure we have the original_df
        if not hasattr(detector, 'original_df') or detector.original_df is None:
            detector.load_dataset()
        
        df = detector.original_df
        fake_news = df[df['label'] == 0]
        if fake_news.empty:
            return jsonify({'error': 'No fake news available in dataset'}), 404
        
        row = fake_news.sample(1).iloc[0]
        
        # Get title and text directly from dataset columns
        title = str(row.get('title', '')).strip()
        text = str(row.get('text', '')).strip()
        
        # Fallback if title is empty
        if not title or title.lower() in ['nan', 'none', '']:
            # Extract title from first sentence of text
            sentences = text.split('.')
            if len(sentences) > 1 and len(sentences[0]) < 150:
                title = sentences[0].strip()
            else:
                title = text[:100].strip() + "..." if len(text) > 100 else text[:100]
        
        return jsonify({
            'title': title,
            'text': text,
            'label': 'fake'
        })
    except Exception as e:
        logger.error(f"Error in random_fake_news: {e}")
        return jsonify({'error': f'Failed to fetch fake news: {str(e)}'}), 500

# Add cleanup route for manual model reset
@app.route('/reset-model', methods=['POST'])
def reset_model():
    try:
        logger.info("Manual model reset requested...")
        detector.cleanup_corrupted_models()
        detector.is_trained = False
        return jsonify({
            'message': 'Model files cleaned up successfully. Next prediction will trigger retraining.',
            'status': 'success'
        })
    except Exception as e:
        logger.error(f"Model reset error: {e}")
        return jsonify({
            'error': f'Model reset failed: {str(e)}',
            'status': 'error'
        })

if __name__ == '__main__':
    logger.info("🚀 Starting Advanced Fake News Detector...")
    
    try:
        # Try to load existing model with timeout protection
        logger.info("Attempting to load existing model...")
        model_loaded = detector.load_model()
        
        if not model_loaded:
            logger.info("No valid existing model found.")
            logger.info("⚠️  Model will be trained on first prediction request to avoid startup delays.")
            logger.info("💡 You can also manually train by sending POST request to /train endpoint.")
        else:
            logger.info("✅ Existing model loaded successfully - ready for predictions!")
    
    except Exception as e:
        logger.error(f"Error during model loading: {e}")
        logger.info("🔄 Cleaning up any corrupted files...")
        detector.cleanup_corrupted_models()
        logger.info("⚠️  Model will be trained on first prediction request.")

    logger.info("🌐 Starting Flask server on http://localhost:5000")
    logger.info("📊 Available endpoints:")
    logger.info("  - POST /analyze - Analyze news article")
    logger.info("  - POST /train - Manual model training") 
    logger.info("  - GET /model-status - Check model status")
    logger.info("  - GET /random-news - Get random news article")
    logger.info("  - POST /reset-model - Reset/cleanup model files")
    
    app.run(debug=True, host='0.0.0.0', port=5000)