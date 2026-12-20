# Medication Management System – AI Service

Prescription OCR and structured medication extraction prototype using **Gemini Vision**.

## Setup

1. Clone the repository and enter the folder:
   ```bash
   cd medication-ai-service
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create your `.env` file from `.env.example` and add your Gemini API key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```
   GEMINI_API_KEY=your_api_key_here
   ```

4. Run the script on a sample prescription image:
   ```bash
   python read_rx_gemini.py
   ```
   Or pass a custom image path:
   ```bash
   python read_rx_gemini.py path/to/prescription.jpg
   ```

## Output Format

Each extracted field returns:
- `value`: extracted string or `null` if missing/unclear
- `confidence`: float between `0.0` and `1.0`
- `needs_review`: `true` if `value` is `null` or `confidence < 0.8`
