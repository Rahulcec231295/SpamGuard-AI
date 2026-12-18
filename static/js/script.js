const form = document.getElementById("predict-form");
const textarea = document.getElementById("email_text");
const clearBtn = document.getElementById("clear-btn");
const charCount = document.getElementById("char-count");
const resultBody = document.getElementById("result-body");
const resultPlaceholder = document.getElementById("result-placeholder");
const resultBadge = document.getElementById("result-badge");
const resultConfidence = document.getElementById("result-confidence");
const resultExplanation = document.getElementById("result-explanation");
const resultError = document.getElementById("result-error");
const meterFill = document.getElementById("confidence-meter");
const checkBtn = document.getElementById("check-btn");
const navToggle = document.getElementById("nav-toggle");
const siteNav = document.getElementById("site-nav");
const maxLength = textarea ? Number(textarea.getAttribute("maxlength") || 8000) : 8000;
const modelReady = Boolean(checkBtn) && !checkBtn.disabled;

const SAMPLE_MESSAGES = {
    spam: "Congratulations! You have won a $1000 gift card. Click this link immediately to claim your prize before it expires: http://bit.ly/free-prize",
    ham: "Hi Maya, can we move tomorrow's project review to 3pm? I will send the agenda and notes after the meeting.",
};

function updateCount() {
    if (!charCount || !textarea) {
        return;
    }
    charCount.textContent = `${textarea.value.length} / ${maxLength}`;
}

function showError(message) {
    if (!resultError) {
        return;
    }
    resultError.textContent = message;
    resultError.classList.remove("hidden");
    resultBody?.classList.add("hidden");
    resultPlaceholder?.classList.add("hidden");
}

function showResult(payload) {
    if (!resultBadge || !resultConfidence || !resultExplanation) {
        return;
    }
    resultError?.classList.add("hidden");
    resultPlaceholder?.classList.add("hidden");
    resultBody?.classList.remove("hidden");
    resultBadge.textContent = payload.label;
    resultBadge.className = `badge ${payload.is_spam ? "spam" : "ham"}`;
    resultConfidence.textContent = `Model confidence: ${Number(payload.confidence).toFixed(2)}%`;
    resultExplanation.textContent = payload.explanation;
    if (meterFill) {
        meterFill.style.width = `${Math.max(0, Math.min(100, Number(payload.confidence) || 0))}%`;
    }
}

function resetResult() {
    resultError?.classList.add("hidden");
    resultBody?.classList.add("hidden");
    resultPlaceholder?.classList.remove("hidden");
    if (meterFill) {
        meterFill.style.width = "0%";
    }
}

if (navToggle && siteNav) {
    navToggle.addEventListener("click", () => {
        const open = siteNav.classList.toggle("open");
        navToggle.setAttribute("aria-expanded", String(open));
    });
}

if (textarea) {
    textarea.addEventListener("input", updateCount);
    updateCount();
}

document.querySelectorAll("[data-sample]").forEach((button) => {
    button.addEventListener("click", () => {
        const key = button.getAttribute("data-sample");
        if (!textarea || !SAMPLE_MESSAGES[key]) {
            return;
        }
        textarea.value = SAMPLE_MESSAGES[key];
        updateCount();
        textarea.focus();
    });
});

if (clearBtn && textarea) {
    clearBtn.addEventListener("click", () => {
        textarea.value = "";
        updateCount();
        resetResult();
        textarea.focus();
    });
}

if (form && textarea && checkBtn) {
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const emailText = textarea.value.trim();
        if (!emailText) {
            showError("Please paste an email message before checking.");
            return;
        }

        checkBtn.disabled = true;
        checkBtn.textContent = "Checking…";
        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ email_text: emailText }),
            });
            const data = await response.json();
            if (!response.ok || !data.ok) {
                showError(data.error || "Prediction failed.");
                return;
            }
            showResult(data);
        } catch (error) {
            showError("Could not reach the server. Make sure the Flask app is running.");
        } finally {
            checkBtn.disabled = !modelReady;
            checkBtn.textContent = "Check Email";
        }
    });
}
