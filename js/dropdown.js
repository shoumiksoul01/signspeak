// Accessible custom dropdown that wraps a native <select>.
// The <select> stays in the DOM as the source of truth: its options, .value, .disabled and
// "change" event keep working, so existing code (model switching, speech voices) is untouched.
// The popup is attached to <body> with fixed positioning, so no parent can clip it.

const SVG_NS = "http://www.w3.org/2000/svg";
let uid = 0;

function icon(id, cls = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", `icon ${cls}`.trim());
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#i-${id}`);
  svg.append(use);
  return svg;
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

export class Dropdown {
  // describe(optionEl) -> { title, sub, badge?, icon? }   (badge: short text tile; icon: sprite id)
  constructor(select, { title, triggerIcon, describe }) {
    this.select = select;
    this.describe = describe;
    this.title = title;
    this.id = `dd${++uid}`;
    this.activeIndex = 0;
    this.items = [];
    this.typed = "";
    this.typedTimer = 0;
    this.isOpen = false;

    const field = select.closest(".select-field");
    this.field = field;
    field.classList.add("dd-field");
    const label = field.querySelector(".field-label");
    label.id = `${this.id}-label`;

    // Trigger button
    const btn = el("button", "dd-trigger");
    btn.type = "button";
    btn.id = `${this.id}-btn`;
    btn.setAttribute("aria-haspopup", "listbox");
    btn.setAttribute("aria-expanded", "false");
    btn.setAttribute("aria-controls", `${this.id}-list`);
    this.valueEl = el("span", "dd-value");
    this.valueEl.id = `${this.id}-value`;
    btn.setAttribute("aria-labelledby", `${label.id} ${this.valueEl.id}`);
    btn.append(icon(triggerIcon, "dd-lead"), label, this.valueEl, icon("chevron", "dd-chev"));
    this.btn = btn;
    field.append(btn);

    // Hide the native control but keep it in the DOM.
    select.classList.add("dd-native");
    select.tabIndex = -1;
    select.setAttribute("aria-hidden", "true");

    // Popup
    const pop = el("div", "dd-pop");
    pop.hidden = true;
    this.popTitle = el("div", "dd-title", "");
    const list = el("ul", "dd-list");
    list.id = `${this.id}-list`;
    list.setAttribute("role", "listbox");
    list.tabIndex = -1;
    list.setAttribute("aria-labelledby", label.id);
    pop.append(this.popTitle, list);
    document.body.append(pop);
    this.pop = pop;
    this.list = list;

    this.bind();
    this.patchSelect();
    this.refresh();
  }

  get options() {
    return [...this.select.options].filter((o) => !o.disabled);
  }

  // Programmatic changes (select.value = "mlp", select.disabled = true) must update the UI too.
  patchSelect() {
    const sel = this.select;
    for (const prop of ["value", "disabled"]) {
      const desc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, prop);
      if (!desc) continue;
      Object.defineProperty(sel, prop, {
        configurable: true,
        get() { return desc.get.call(this); },
        set: (v) => { desc.set.call(sel, v); this.refresh(); },
      });
    }
    // Options added later (voices load asynchronously).
    new MutationObserver(() => this.refresh()).observe(sel, { childList: true, subtree: true });
  }

  refresh() {
    const sel = this.select;
    const opt = sel.options[sel.selectedIndex];
    this.btn.disabled = sel.disabled || sel.options.length === 0;
    if (sel.disabled && sel.options.length > 0) this.btn.setAttribute("aria-busy", "true");
    else this.btn.removeAttribute("aria-busy");
    this.valueEl.textContent = opt ? this.describe(opt).title : "";
    if (this.isOpen) {
      this.build();
      this.place();
      this.setActive(Math.min(this.activeIndex, this.items.length - 1), false);
    }
  }

  build() {
    const sel = this.select;
    this.list.textContent = "";
    this.items = [];
    this.options.forEach((opt) => {
      const d = this.describe(opt);
      const li = el("li", "dd-option");
      li.setAttribute("role", "option");
      li.id = `${this.id}-o${this.items.length}`;
      li.setAttribute("aria-selected", String(opt === sel.options[sel.selectedIndex]));
      const tile = el("span", "dd-tile");
      tile.setAttribute("aria-hidden", "true");
      if (d.icon) tile.append(icon(d.icon));
      else tile.textContent = d.badge || "";
      const text = el("span", "dd-text");
      text.append(el("strong", "", d.title));
      if (d.sub) text.append(el("span", "", d.sub));
      li.append(tile, text, icon("check", "dd-tick"));
      this.list.append(li);
      this.items.push({ li, opt });
    });
    this.popTitle.textContent = this.title(this.items.length);
  }

  setActive(i, scroll = true) {
    const n = this.items.length;
    if (!n) return;
    this.activeIndex = (i + n) % n;
    this.items.forEach(({ li }, j) => li.classList.toggle("active", j === this.activeIndex));
    const li = this.items[this.activeIndex].li;
    this.list.setAttribute("aria-activedescendant", li.id);
    if (scroll) li.scrollIntoView({ block: "nearest" });
  }

  place() {
    const r = this.btn.getBoundingClientRect();
    const vw = document.documentElement.clientWidth;
    const vh = window.innerHeight;
    const pop = this.pop;
    const width = Math.min(Math.max(r.width, 320), vw - 16);
    const left = Math.min(Math.max(8, r.left), vw - width - 8);
    pop.style.width = `${width}px`;
    pop.style.left = `${left}px`;
    pop.style.maxHeight = "";
    const natural = Math.min(pop.scrollHeight, 380);
    const below = vh - r.bottom - 14;
    const above = r.top - 14;
    const up = below < Math.min(natural, 220) && above > below;
    pop.dataset.side = up ? "up" : "down";
    pop.style.maxHeight = `${Math.min(380, Math.max(120, up ? above : below))}px`;
    if (up) { pop.style.top = "auto"; pop.style.bottom = `${vh - r.top + 8}px`; }
    else { pop.style.bottom = "auto"; pop.style.top = `${r.bottom + 8}px`; }
    const ox = Math.max(16, Math.min(r.left + r.width / 2 - left, width - 16));
    pop.style.setProperty("--dd-origin-x", `${ox}px`);
  }

  open() {
    if (this.isOpen || this.btn.disabled) return;
    document.dispatchEvent(new CustomEvent("dd-open", { detail: this }));
    this.isOpen = true;
    this.build();
    this.pop.classList.remove("closing");
    this.pop.hidden = false;
    this.btn.setAttribute("aria-expanded", "true");
    this.place();
    const cur = this.select.options[this.select.selectedIndex];
    this.setActive(Math.max(0, this.items.findIndex(({ opt }) => opt === cur)));
    this.list.focus({ preventScroll: true });
  }

  close(returnFocus = true) {
    if (!this.isOpen) return;
    this.isOpen = false;
    this.btn.setAttribute("aria-expanded", "false");
    this.pop.classList.add("closing");
    const finish = () => {
      if (this.isOpen) return;
      this.pop.hidden = true;
      this.pop.classList.remove("closing");
    };
    this.pop.addEventListener("animationend", finish, { once: true });
    setTimeout(finish, 220);
    if (returnFocus) this.btn.focus({ preventScroll: true });
  }

  choose(i) {
    const item = this.items[i];
    if (!item) return;
    const sel = this.select;
    if (sel.selectedIndex !== item.opt.index) {
      sel.selectedIndex = item.opt.index;
      this.refresh();
      sel.dispatchEvent(new Event("change", { bubbles: true }));
    }
    this.close(true);
  }

  typeahead(ch) {
    clearTimeout(this.typedTimer);
    this.typed += ch.toLowerCase();
    this.typedTimer = setTimeout(() => (this.typed = ""), 700);
    const titles = this.items.map(({ opt }) => this.describe(opt).title.toLowerCase());
    const start = this.typed.length === 1 ? this.activeIndex + 1 : this.activeIndex;
    for (let k = 0; k < titles.length; k++) {
      const j = (start + k) % titles.length;
      if (titles[j].startsWith(this.typed)) return this.setActive(j);
    }
  }

  bind() {
    this.btn.addEventListener("click", () => (this.isOpen ? this.close() : this.open()));
    this.btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        this.open();
      }
    });

    this.list.addEventListener("click", (e) => {
      const li = e.target.closest('[role="option"]');
      if (li) this.choose(this.items.findIndex((it) => it.li === li));
    });
    this.list.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch") return;
      const i = this.items.findIndex((it) => it.li === e.target.closest('[role="option"]'));
      if (i >= 0 && i !== this.activeIndex) this.setActive(i, false);
    });
    this.list.addEventListener("keydown", (e) => {
      const n = this.items.length;
      e.stopPropagation(); // keep Space / Backspace / Enter from reaching the page shortcuts
      switch (e.key) {
        case "ArrowDown": this.setActive(this.activeIndex + 1); break;
        case "ArrowUp": this.setActive(this.activeIndex - 1); break;
        case "Home": this.setActive(0); break;
        case "End": this.setActive(n - 1); break;
        case "PageDown": this.setActive(Math.min(n - 1, this.activeIndex + 6)); break;
        case "PageUp": this.setActive(Math.max(0, this.activeIndex - 6)); break;
        case "Enter":
        case " ": this.choose(this.activeIndex); break;
        case "Escape": this.close(); break;
        case "Tab": this.close(true); return; // focus is back on the trigger; Tab moves on from there
        default:
          if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) this.typeahead(e.key);
          return;
      }
      e.preventDefault();
    });

    document.addEventListener("pointerdown", (e) => {
      if (this.isOpen && !this.pop.contains(e.target) && !this.btn.contains(e.target)) this.close(false);
    });
    document.addEventListener("dd-open", (e) => { if (e.detail !== this) this.close(false); });
    const reposition = (e) => {
      if (!this.isOpen || (e && e.target instanceof Node && this.pop.contains(e.target))) return;
      const r = this.btn.getBoundingClientRect();
      if (r.bottom < 0 || r.top > window.innerHeight) return this.close(false);
      this.place();
    };
    window.addEventListener("scroll", reposition, true);
    window.addEventListener("resize", reposition);
  }
}
