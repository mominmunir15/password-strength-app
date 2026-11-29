// Frontend logic: send the password to the backend and show the answer.

const input = document.getElementById("password");
const toggle = document.getElementById("toggle");
const result = document.getElementById("result");
const labelEl = document.getElementById("label");
const confEl = document.getElementById("confidence");
const errorEl = document.getElementById("error");
const meter = document.getElementById("meter-fill");

const COLORS = { weak: "#d64545", medium: "#e8a317", strong: "#2e9e5b" };
const METER_WIDTH = { weak: "33%", medium: "66%", strong: "100%" };

let timer = null;

// Show / hide the password text
toggle.addEventListener("click", () => {
  const hidden = input.type === "password";
  input.type = hidden ? "text" : "password";
  toggle.textContent = hidden ? "Hide" : "Show";
});

// Wait 250 ms after the user stops typing, then ask the backend
input.addEventListener("input", () => {
  clearTimeout(timer);
  timer = setTimeout(() => checkPassword(input.value), 250);
});

async function checkPassword(password) {
  errorEl.textContent = "";
  if (password === "") {
    resetView();
    return;
  }
  try {
    // ---- this is the frontend -> backend connection ----
    const response = await fetch("predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password: password }),
    });
    const data = await response.json();
    if (!response.ok) {
      resetView();
      errorEl.textContent = data.error || "Something went wrong.";
      return;
    }
    showResult(data);
  } catch (err) {
    resetView();
    errorEl.textContent = "Cannot reach the backend server. Is app.py running?";
  }
}

function showResult(data) {
  result.className = "result " + data.label;
  labelEl.textContent = data.label;
  confEl.textContent = "Confidence: " + (data.confidence * 100).toFixed(1) + "%";

  meter.style.width = METER_WIDTH[data.label];
  meter.style.background = COLORS[data.label];

  for (const [name, value] of Object.entries(data.counts)) {
    document.getElementById("c-" + name).textContent = value;
  }
  for (const [name, p] of Object.entries(data.probabilities)) {
    document.getElementById("p-" + name).style.width = (p * 100) + "%";
    document.getElementById("pv-" + name).textContent = (p * 100).toFixed(0) + "%";
  }
}

function resetView() {
  result.className = "result idle";
  labelEl.textContent = "-";
  confEl.textContent = "";
  meter.style.width = "0";
  ["lowercase", "uppercase", "numerical", "special", "length"].forEach(
    (n) => (document.getElementById("c-" + n).textContent = "0")
  );
  ["weak", "medium", "strong"].forEach((n) => {
    document.getElementById("p-" + n).style.width = "0";
    document.getElementById("pv-" + n).textContent = "0%";
  });
}
