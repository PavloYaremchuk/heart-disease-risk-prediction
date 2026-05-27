
let lastResult = null;
let lastInputData = null;

document.getElementById('predictionForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = e.target.querySelector('button[type="submit"]');
    const originalText = btn.innerText;
    btn.innerText = "Analyzing...";
    btn.disabled = true;

    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData.entries());

    // Convert types
    const payload = {
        age: parseFloat(data.age),
        trestbps: parseFloat(data.trestbps),
        chol: parseFloat(data.chol),
        thalch: parseFloat(data.thalch),
        oldpeak: parseFloat(data.oldpeak),
        sex: data.sex,
        cp: data.cp,
        fbs: data.fbs === 'true',
        restecg: data.restecg,
        exang: data.exang === 'true',
        slope: data.slope
    };

    lastInputData = payload;

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) throw new Error('Prediction failed');

        const result = await response.json();
        lastResult = result;

        // Show result
        document.getElementById('result').style.display = 'block';

        // Animate Gauge
        updateGauge(result.risk_percentage);

        // Show SHAP
        const shapImg = document.getElementById('shap-image');
        shapImg.src = result.shap_image;
        document.getElementById('shap-container').style.display = 'block';

        // Scroll to result
        document.getElementById('result').scrollIntoView({ behavior: 'smooth' });

    } catch (err) {
        alert("Error: " + err.message);
    } finally {
        btn.innerText = originalText;
        btn.disabled = false;
    }
});

function updateGauge(score) {
    const needle = document.getElementById('gauge-needle');
    const scoreText = document.getElementById('score-text');

    // Map score 0-100 to degrees -90 (left) to 90 (right)
    const deg = (score / 100) * 180 - 90;

    // Animate
    setTimeout(() => {
        needle.style.transform = `rotate(${deg}deg)`;
    }, 100);

    // Counter animation
    let current = 0;
    const interval = setInterval(() => {
        if (current >= score) {
            current = score;
            clearInterval(interval);
        } else {
            current++;
        }
        scoreText.innerText = current + "%";

        // Dynamic Color
        if (current < 20) scoreText.style.color = "#4caf50";
        else if (current < 60) scoreText.style.color = "#ff9800";
        else scoreText.style.color = "#f44336";

    }, 10);
}

document.getElementById('downloadBtn').addEventListener('click', async () => {
    if (!lastResult || !lastInputData) return;

    const btn = document.getElementById('downloadBtn');
    btn.disabled = true;
    btn.innerText = "Generating PDF...";

    try {
        const payload = {
            data: lastInputData,
            risk_percentage: lastResult.risk_percentage,
            shap_image: lastResult.shap_image
        };

        const response = await fetch('/generate_report', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) throw new Error("Report generation failed");

        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = "cardio_risk_report.pdf";
        document.body.appendChild(a);
        a.click();

        window.URL.revokeObjectURL(url);
        a.remove();

    } catch (err) {
        alert("Error generating report: " + err.message);
    } finally {
        btn.disabled = false;
        btn.innerText = "📄 Download Medical PDF Report";
    }
});
