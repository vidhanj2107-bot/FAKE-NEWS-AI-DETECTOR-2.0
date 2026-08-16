async function analyzeNews() {
    // 1. Get UI Elements
    const input = document.getElementById('newsInput').value;
    const btn = document.getElementById('btn');
    const resultSection = document.getElementById('resultSection');
    const meter = document.getElementById('meter');
    const resultText = document.getElementById('resultText');
    const details = document.getElementById('details');

    // 2. Basic Validation
    if (input.trim().length < 10) {
        alert("Please paste a longer headline.");
        return;
    }

    // 3. UI Loading State
    btn.innerText = "Analyzing...";
    btn.disabled = true;
    resultSection.classList.remove('hidden');

    try {
        // 4. Send request to Backend (Vercel-friendly relative path)
        const response = await fetch('http://127.0.0.1:5000/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: input })
        });

        // 5. Parse Response
        const data = await response.json();
        
        if (data.error) {
            alert("AI Error: " + data.error);
            return;
        }

        // 6. Update UI with AI results
        // Set meter width based on confidence
        meter.style.width = data.confidence + "%";
        
        // Change colors and text based on REAL or FAKE prediction
        if (data.prediction === "FAKE") {
            resultText.innerText = "High Risk Alert";
            resultText.style.color = "#f87171"; // Red
            meter.style.backgroundColor = "#f87171";
        } else {
            resultText.innerText = "Likely Credible";
            resultText.style.color = "#4ade80"; // Green
            meter.style.backgroundColor = "#4ade80";
        }

        details.innerText = `AI Analysis: ${data.confidence}% confidence.`;

    } catch (error) {
        console.error("Connection error:", error);
        alert("Error connecting to backend. If testing locally, make sure your Flask server is running on port 5000.");
    } finally {
        // 7. Reset Button
        btn.innerText = "Analyze Credibility";
        btn.disabled = false;
    }
}