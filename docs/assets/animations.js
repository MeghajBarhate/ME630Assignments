for (const button of document.querySelectorAll(".animation-load")) {
  button.addEventListener("click", () => {
    const output = button.closest(".animation-output");
    const player = output.querySelector(".animation-player");
    const status = output.querySelector(".animation-status");
    const script = document.createElement("script");

    button.disabled = true;
    status.textContent = "Loading animation…";

    script.addEventListener("load", () => {
      output.querySelector(".animation-preview").hidden = true;
      player.hidden = false;
      button.hidden = true;
      status.textContent = "";
      player.querySelector("input[type=range]").focus();
    });

    script.addEventListener("error", () => {
      status.textContent = "The animation could not load. Select Load animation to retry.";
      button.disabled = false;
      script.remove();
    });

    script.src = button.dataset.animation;
    player.append(script);
  });
}
