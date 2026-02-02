// static/script.js
class CookingMonitor {
  constructor() {
    this.updateInterval = setInterval(() => this.updateStatus(), 1000);
    this.updateStatus();
  }

  async updateStatus() {
    try {
      const response = await fetch("/status");
      const status = await response.json();
      this.renderStatus(status);
    } catch (error) {
      console.error("Error updating status:", error);
    }
  }

  renderStatus(status) {
    const statusElement = document.getElementById("status");
    statusElement.innerHTML = this.createStatusHTML(status);
  }

  createStatusHTML(status) {
    return `
            <h2>Step ${status.step_number}/${status.total_steps}: ${
      status.step_title
    }</h2>
            <div class="progress-bar">
                <div class="progress" style="width: ${
                  status.step_confidence
                }%"></div>
            </div>
            <p><strong>Instruction:</strong> ${status.step_instruction}</p>
            <p><strong>Current Pose:</strong> <span class="pose">${
              status.current_pose
            }</span></p>
            <p><strong>Detected Utensils:</strong> ${
              status.detected_utensils.join(", ") || "None"
            }</p>
            <p><strong>Detected Ingredients:</strong> ${
              status.detected_ingredients.join(", ") || "None"
            }</p>
            <p><strong>Step Confidence:</strong> ${status.step_confidence}%</p>
            <p><strong>Timer:</strong> <span class="timer ${
              status.timer.is_overtime ? "overtime" : ""
            }">
                ${status.timer.remaining_formatted} ${
      status.timer.paused ? "(Paused)" : ""
    }
            </span></p>
            <p><strong>Tips:</strong> ${status.tips}</p>
        `;
  }

  async nextStep() {
    await this.makeRequest("/next_step", "POST");
  }

  async prevStep() {
    await this.makeRequest("/prev_step", "POST");
  }

  async resetRecipe() {
    await this.makeRequest("/reset", "POST");
  }

  async toggleTimer() {
    await this.makeRequest("/pause_timer", "POST");
  }

  async makeRequest(url, method) {
    try {
      await fetch(url, { method });
      this.updateStatus();
    } catch (error) {
      console.error("Request failed:", error);
    }
  }
}

// Initialize the monitor when page loads
document.addEventListener("DOMContentLoaded", () => {
  window.monitor = new CookingMonitor();
});
