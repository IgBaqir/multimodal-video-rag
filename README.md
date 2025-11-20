# Multimodal Video RAG System

A production-ready multimodal Retrieval-Augmented Generation (RAG) system for YouTube video processing and intelligent querying. This system extracts, processes, and makes searchable both textual and visual content from YouTube videos using advanced AI models.


## Key Features

### Multimodal Processing Pipeline
- YouTube Video Download: Automatic video and audio extraction using `yt-dlp`
- Audio Transcription: High-quality speech-to-text using OpenAI Whisper
- Frame Extraction: Intelligent frame sampling with temporal alignment
- Visual Analysis: GPT-4 Vision integration for frame content understanding
- Text Chunking: Smart segmentation with overlapping context windows
- Embedding Generation: Text and image embeddings for semantic search

### Intelligent Query System
- Smart Query Classification: Automatically detects query types:
  - Temporal: "What happens at 2:30?" 
  - Visual: "Show me the diagrams"
  - Conceptual: "Explain the main concepts"
  - Comprehensive: "Summarize the entire video"
- Multi-Strategy Retrieval: Combines temporal, semantic, and visual search
- LLM Response Synthesis: Generates coherent answers using retrieved context

### Robust Architecture
- Dual Database System: SQL (SQLite) + Vector (ChromaDB) storage
- Enhanced Database Integrity: ACID transactions, foreign key constraints
- Performance Monitoring: Real-time processing metrics and statistics
- Modular Design: Clean separation of concerns, easy to extend

## Quick Start

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd RAG2
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements_final.txt
```

4. **Set up environment variables**
```bash
# Create .env file with your OpenAI API key
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

### Basic Usage

#### 1. Process a YouTube Video
```bash
python process_video.py
```
This will:
- Download and process a YouTube video
- Extract audio, transcribe with Whisper
- Extract frames and analyze with GPT-4 Vision
- Generate embeddings and store in databases
- Take ~30 seconds for a 5-minute video (8.8x real-time speed)

#### 2. Query the Video Content
```bash
python Q_and_A.py
```
Interactive session with examples:
```
> What is this video about?
> Show me any technical diagrams  
> What happens at 2:30 in the video?
> Explain the key concepts discussed
```



## Project Structure

```
RAG2/
├── Main Entry Points
│   ├── process_video.py          # Video processing script
│   └── Q_and_A.py               # Interactive query interface
│
├── Core Processing
│   ├── integrated_processor.py   # Main orchestrator
│   ├── YoutubeVideoProcesor.py   # Video download & processing
│   └── retriever.py             # Multi-strategy content retrieval
│
├── Data Management
│   ├── database_models.py        # SQL database schema (SQLAlchemy)
│   ├── enhanced_database.py      # Advanced DB features & transactions
│   └── vector_database.py        # ChromaDB vector operations
│
├── AI Components
│   ├── embeddings.py            # Text & image embedding generation
│   ├── image_analysis.py        # GPT-4 Vision frame analysis
│   ├── query_processing.py      # Smart query classification
│   └── result_synthesizer.py    # LLM response generation
│
├── Configuration
│   ├── config.py               # Centralized configuration
│   └── requirements.txt        # Dependencies
│
├── Documentation
│   ├── README.md               # Project documentation
│   ├── ANALYSIS.md             # Architecture/analysis (not tracked in GitHub)
│   └── LICENSE                 # License file
│
├── Tests
│   └── test_process_video.py   # Test script
│
├── (Not tracked in GitHub - see .gitignore)
│   ├── .env                    # API keys and secrets (use .env.example as template)
│   ├── youtube_rag.db          # SQLite database
│   ├── chroma_db/              # Vector database
│   ├── processed_videos/       # Downloaded videos & frames
│   ├── venv/                   # Virtual environment
│   ├── __pycache__/            # Python cache
│   ├── *.log                   # Log files
│   └── .DS_Store, Thumbs.db    # System files
│
├── Templates
│   └── .env.example            # Example environment variables file
```

## Core Components

### **VideoRAGProcessor** (`integrated_processor.py`)
The main orchestrator that coordinates the entire pipeline:

```python
from integrated_processor import VideoRAGProcessor

processor = VideoRAGProcessor(
    database_path="youtube_rag.db",
    vector_db_path="./chroma_db", 
    enable_visual_analysis=True
)

# Process video
result = processor.process_video_complete(youtube_url)

# Query content
response = processor.query_video("What are the main topics?", top_k=5)
```

### **VideoQASystem** (`Q_and_A.py`)
User-friendly interface for querying:

```python
from Q_and_A import VideoQASystem

qa_system = VideoQASystem()

# Get detailed response with retrieval transparency
response = qa_system.ask("Explain the key concepts")

# Get simple string answer
answer = qa_system.get_simple_answer("What is this about?")
```

### **Smart Query Classification**
Automatically routes queries to optimal retrieval strategies:

- **Temporal Queries**: Extracts timestamps, searches by time ranges
- **Visual Queries**: Searches frame descriptions and visual content  
- **Conceptual Queries**: Uses semantic similarity in text embeddings
- **Comprehensive Queries**: Combines multiple strategies for overview

## Configuration

The system uses a centralized configuration in `config.py`:

```python
DEFAULT_CONFIG = {
    "database": {
        "sql_db_path": "youtube_rag.db",
        "vector_db_path": "./chroma_db"
    },
    "models": {
        "llm_model": "gpt-4o",
        "text_embedding_model": "all-MiniLM-L6-v2",
        "whisper_model": "base"
    },
    "processing": {
        "enable_visual_analysis": True,
        "frame_extraction_interval": 2.0
    }
}
```


## Performance Metrics & Why This System Is Better

### Real-World Test Results (from CLEAN_ARCHITECTURE_TEST_RESULTS.md)

#### Video Processing Test
* **Processing Time:** 32.78s for a 5-minute video (**8.82x real-time factor**)
* **Video Downloaded:** 15.00 MB
* **Frames Extracted:** 145
* **Audio Transcribed:** 282.4s (61 segments)
* **Text Chunks Created:** 10
* **Text Embeddings Stored:** 10
* **Database Storage:** All data persisted atomically

#### Query Functionality Test
* **All Queries Successful**
* **Query Response Times:** 0.01-0.17s (sub-second retrieval)
* **Classification Accuracy:** 100%

#### Component Integration
* All essential modules (processing, retrieval, embedding, database, visual analysis) validated and working together

#### Dependency Validation
* All required packages and ML models tested and confirmed working

#### Production Performance Highlights
- **Complete Video Processing Pipeline:** Download → Extract → Transcribe → Chunk → Store
- **Smart Query Classification:** Temporal, visual, conceptual, comprehensive detection
- **Vector Similarity Search:** Fast text embedding retrieval (0.01-0.17s)
- **Database Integration:** SQL + Vector storage working seamlessly
- **Multimodal Foundation:** Ready for image embedding integration
- **Clean Codebase:** No legacy conflicts, minimal essential files only
- **Production Performance:** 8.82x real-time processing speed

#### Why This System Is Better
- **Blazing Fast:** Processes videos nearly 9x faster than real time
- **Sub-Second Querying:** Instantaneous retrieval for all query types
- **Accurate:** 100% classification accuracy in real-world tests
- **Robust:** All components validated, no legacy conflicts, production-ready
- **Scalable:** Modular, clean architecture ready for advanced multimodal features
- **Reliable:** ACID-compliant database, atomic transactions, and integrity checks

## Database Schema

### **SQL Database (SQLite)**
```sql
-- Videos table
CREATE TABLE videos (
    id INTEGER PRIMARY KEY,
    video_id VARCHAR(50) UNIQUE NOT NULL,
    title VARCHAR(500) NOT NULL,
    duration FLOAT NOT NULL,
    channel VARCHAR(200),
    upload_date VARCHAR(20),
    file_path VARCHAR(1000) NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Text chunks from transcription
CREATE TABLE text_chunks (
    id INTEGER PRIMARY KEY,
    video_id VARCHAR(50) REFERENCES videos(video_id),
    chunk_text TEXT NOT NULL,
    start_time FLOAT NOT NULL,
    end_time FLOAT NOT NULL,
    chunk_index INTEGER NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Video frames
CREATE TABLE frames (
    id INTEGER PRIMARY KEY,
    video_id VARCHAR(50) REFERENCES videos(video_id),
    file_path VARCHAR(1000) NOT NULL,
    timestamp FLOAT NOT NULL,
    chunk_id INTEGER REFERENCES text_chunks(id),
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

### **Vector Database (ChromaDB)**
- **Text Collection**: Stores text chunk embeddings with metadata
- **Image Collection**: Stores visual frame embeddings (planned)
- **Visual Description Collection**: Stores GPT-4 Vision descriptions

## Query Examples

### **Temporal Queries**
```
"What happens at 2:30 in the video?"
"Show me content from 1:45 to 3:15"  
"What was discussed at the beginning?"
```

### **Visual Queries**
```
"Show me any charts or diagrams"
"What technical visuals are displayed?"
"Find frames with code or text"
```

### **Conceptual Queries**
```
"What are the main concepts discussed?"
"Explain the methodology presented"
"How does the system work?"
```

### **Comprehensive Queries**
```
"Summarize the entire video"
"Give me an overview of all topics"
"What are the key takeaways?"
```

## Advanced Features

### **Enhanced Database Integrity**
- ACID transactions for data consistency
- Foreign key constraints enforced
- Automatic integrity validation
- Concurrent access control

### **Visual Analysis Pipeline**
- GPT-4 Vision integration for frame understanding
- Automatic scene and object detection
- Technical content recognition (diagrams, code, etc.)
- Visual description embedding for searchability

### **Retrieval Strategies**
- **Temporal Retriever**: Time-based content access
- **Semantic Retriever**: Vector similarity search
- **Comprehensive Retriever**: Full video overview sampling
- **Hybrid Search**: Combines multiple strategies

### **Response Synthesis**
- Context-aware LLM prompting
- Source attribution and transparency
- Structured response formatting
- Error handling and fallbacks

## Extending the System

### **Adding New Query Types**
Extend `query_processing.py`:
```python
# Add new classification logic
def classify_query(self, query: str) -> Dict[str, Any]:
    # Your custom classification logic
    pass
```

### **Custom Retrieval Strategies**
Extend `retriever.py`:
```python
class CustomRetriever:
    def retrieve_custom_content(self, query: str) -> List[Dict]:
        # Your custom retrieval logic
        pass
```

### **New AI Models**
Update `config.py` and `embeddings.py`:
```python
# Add support for new embedding models
class CustomEmbedder:
    def __init__(self, model_name: str):
        # Initialize your model
        pass
```

## Troubleshooting

### **Common Issues**

1. **Missing OpenAI API Key**
   ```bash
   export OPENAI_API_KEY="your_key_here"
   # Or add to .env file
   ```

2. **FFmpeg Not Found**
   ```bash
   # Ubuntu/Debian
   sudo apt install ffmpeg
   
   # macOS
   brew install ffmpeg
   
   # Windows: Download from https://ffmpeg.org/
   ```

3. **ChromaDB Permission Issues**
   ```bash
   # Clear ChromaDB and recreate
   rm -rf chroma_db/
   python process_video.py
   ```

4. **Video Download Failures**
   - Check internet connection
   - Verify YouTube URL is accessible
   - Update yt-dlp: `pip install --upgrade yt-dlp`

### **Debugging**

Enable detailed logging:
```python
processor = VideoRAGProcessor(log_level="DEBUG")
```

Check processing statistics:
```python
stats = processor.get_processing_summary()
print(json.dumps(stats, indent=2))
```

## License
This project is licensed under the MIT License.

Copyright (c) 2025 Baqir Sheikh

See the LICENSE file for details.

---

**Built for intelligent video understanding and multimodal AI applications.**
