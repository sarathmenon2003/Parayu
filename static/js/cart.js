/**
 * Real-time Paper Order Slip renderer for Parayu (supports Mock, Fallback & Swiggy Instamart).
 */
window.ParayuCart = (() => {
  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInr(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return null;
    const num = Number(val);
    return Number.isInteger(num) ? `₹${num}` : `₹${num.toFixed(2)}`;
  }

  function renderCart(snapshot, userProfile) {
    const items = snapshot.items || [];
    const container = document.getElementById("orderListContainer");
    const summaryBox = document.getElementById("summaryBox");
    const clearBtn = document.getElementById("clearBtn");
    const confirmedCard = document.getElementById("confirmedCard");
    const badge = document.getElementById("cartModeBadge");
    const feeBox = document.getElementById("feeBreakdown");
    const confirmBtn = document.getElementById("confirmBtn");

    const cartState = snapshot.cart_state || (snapshot.commerce_provider === "instamart" ? "draft" : "mock");
    const checkoutEnabled = snapshot.checkout_enabled !== false && snapshot.commerce_provider !== "instamart";

    badge.className = "mode-pill" + (cartState === "synced" ? " synced" : cartState === "draft" ? " draft" : "");
    badge.textContent =
      cartState === "synced"
        ? "Synced with Instamart"
        : cartState === "draft"
          ? "Draft Cart (Estimated)"
          : "Local Store";

    if (snapshot.confirmed_order && checkoutEnabled) {
      const o = snapshot.confirmed_order;
      confirmedCard.style.display = "block";
      confirmedCard.innerHTML = `
        <h3>Order Confirmed</h3>
        <p>
          <strong>${escapeHtml(o.order_id)}</strong> · ₹${escapeHtml(o.total_inr)} (${escapeHtml(o.payment_mode)})<br />
          ${escapeHtml(o.items_summary || "")}<br />
          Arriving in ~${escapeHtml(o.eta_mins)} mins. Simulated demo order — no real payment.
        </p>
      `;
    } else if (items.length > 0 || !checkoutEnabled) {
      confirmedCard.style.display = "none";
    }

    if (!items.length) {
      container.innerHTML = `
        <div class="empty-state">
          Your order list is empty.<br />Items you ask for on the call will appear here in real time.
        </div>
      `;
      summaryBox.style.display = "none";
      clearBtn.style.display = "none";
      return;
    }

    clearBtn.style.display = "inline-block";
    summaryBox.style.display = "block";

    container.innerHTML = `<div class="order-rows">` + items.map((item) => {
      const safeId = escapeHtml(item.id);
      const unitPrice = formatInr(item.price_inr) || "Price pending";
      const lineSub = formatInr(item.subtotal_inr) || "—";
      const revalNote = item.needs_revalidation ? " · Revalidate for new address" : "";
      return `
        <div class="order-row">
          <div class="row-main">
            <div class="row-name">${escapeHtml(item.name)}</div>
            <div class="row-unit">${escapeHtml(item.unit)} · ${unitPrice}${revalNote}</div>
          </div>
          <div class="row-right">
            <div class="stepper">
              <button class="step-btn" aria-label="Decrease" onclick="sendUiCommand({ action: 'change_qty', item_id: '${safeId}', delta: -1 })">−</button>
              <span class="step-val">${escapeHtml(item.qty)}</span>
              <button class="step-btn" aria-label="Increase" onclick="sendUiCommand({ action: 'change_qty', item_id: '${safeId}', delta: 1 })">+</button>
            </div>
            <div class="row-price">${lineSub}</div>
            <button class="remove-x" aria-label="Remove item" onclick="sendUiCommand({ action: 'remove', item_id: '${safeId}' })">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
            </button>
          </div>
        </div>
      `;
    }).join("") + `</div>`;

    const feeRows = [];
    if (cartState === "synced" || cartState === "draft") {
      const subText = formatInr(snapshot.subtotal_inr);
      if (subText) feeRows.push(["Item Subtotal", subText]);
      if (cartState === "draft") {
        feeRows.push(["Handling & Delivery Fees", "Calculated on Instamart sync"]);
      } else {
        feeRows.push(["Handling Fee", formatInr(snapshot.handling_fee_inr) || "Not reported"]);
        feeRows.push([
          "Delivery Fee",
          snapshot.delivery_fee_inr === 0 ? "FREE" : (formatInr(snapshot.delivery_fee_inr) || "Not reported"),
        ]);
        if (snapshot.extra_charges_inr && typeof snapshot.extra_charges_inr === "object") {
          for (const [k, v] of Object.entries(snapshot.extra_charges_inr)) {
            const formatted = formatInr(v);
            if (formatted) feeRows.push([k, formatted]);
          }
        }
        const discText = formatInr(snapshot.discount_inr);
        if (discText) feeRows.push(["Discount", `-${discText}`]);
      }
    }

    if (feeRows.length) {
      feeBox.style.display = "flex";
      feeBox.innerHTML = feeRows
        .map(([label, val]) => `<div class="fee-row"><span>${escapeHtml(label)}</span><span>${escapeHtml(val)}</span></div>`)
        .join("");
    } else {
      feeBox.style.display = "none";
      feeBox.innerHTML = "";
    }

    document.getElementById("totalLabel").textContent =
      snapshot.total_label || (cartState === "synced" ? "Actual Payable Total" : cartState === "draft" ? "Estimated Item Subtotal" : "Total");
    document.getElementById("totalAmount").textContent = formatInr(snapshot.total_inr) || "Pending";

    const etaText = snapshot.eta_mins ? `Estimated delivery ${escapeHtml(snapshot.eta_mins)} mins` : "Live ETA after sync";
    document.getElementById("deliveryInfo").innerHTML = `
      <strong>${escapeHtml(snapshot.payment_mode || "Cash on Delivery")}</strong> · ${etaText}<br />
      ${escapeHtml(snapshot.address || (userProfile ? userProfile.address : ""))}
    `;

    confirmBtn.disabled = !checkoutEnabled;
    confirmBtn.textContent = checkoutEnabled
      ? "Confirm Demo Order"
      : "Live Checkout Disabled (Preview Only)";
  }

  return { renderCart };
})();
