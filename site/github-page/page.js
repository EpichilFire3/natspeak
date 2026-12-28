// The page works without this file: every section, language and version is then shown, in reading order.
"use strict";
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const root = document.documentElement;
root.classList.add("js");

// Kept for the visit (session) or for good (local). A browser may refuse both.
const keep = (box) => ({ get(k) { try { return box().getItem(k); } catch { return null; } }, set(k, v) { try { box().setItem(k, v); } catch { /* refused */ } } });
const forGood = keep(() => localStorage), forVisit = keep(() => sessionStorage);

// Light or dark: the system's choice, until the button is used.
const system = matchMedia("(prefers-color-scheme: dark)");
const mode = () => root.dataset.theme || (system.matches ? "dark" : "light");
const syncMode = () => { root.dataset.mode = mode(); };
const saved = forGood.get("va-theme");
if (saved === "light" || saved === "dark") root.dataset.theme = saved;
syncMode();
system.addEventListener("change", syncMode);
const theme = document.querySelector(".theme");
theme.hidden = false;
theme.addEventListener("click", () => { root.dataset.theme = mode() === "dark" ? "light" : "dark"; syncMode(); forGood.set("va-theme", root.dataset.theme); });

// One clip at a time, and none from a card that is out of sight.
const players = $$("audio");
for (const player of players) player.addEventListener("play", () => players.forEach((other) => other !== player && other.pause()));
const quiet = () => players.forEach((player) => player.closest("[hidden]") && player.pause());

// What both levels of tabs share: roles, one stop in the tab order, and the arrow, Home and End keys.
function tablist(list, tabs, choose) {
  list.setAttribute("role", "tablist");
  tabs.forEach((tab, i) => {
    tab.setAttribute("role", "tab");
    tab.addEventListener("keydown", (event) => {
      const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[event.key];
      if (to === undefined) return;
      event.preventDefault();
      const next = tabs[(to + tabs.length) % tabs.length];
      next.focus();
      choose(next);
    });
  });
  return (chosen) => {
    for (const tab of tabs) {
      tab.setAttribute("aria-selected", tab === chosen);
      tab.tabIndex = tab === chosen ? 0 : -1;
    }
    // Bring the tab into its own row, without moving the page.
    const row = list.closest("nav") || list, box = chosen.getBoundingClientRect(), frame = row.getBoundingClientRect();
    if (box.left < frame.left || box.right > frame.right) row.scrollLeft += box.left - frame.left - 24;
  };
}

// Small tabs. Each shows the parts of its view that carry its value; the language is one choice for the whole page.
const pickers = $$("[data-tabs]").map((list, n) => {
  const key = list.dataset.tabs, buttons = $$("button", list);
  const inCard = list.closest(".card"), scope = inCard || list.closest(".view");
  const items = $$(`[data-${key}]`, scope).filter((el) => !buttons.includes(el) && (inCard || !el.closest(".card")?.querySelector("[data-tabs]")));
  buttons.forEach((b, i) => { b.id = `tab-${n}-${i}`; });
  const mark = tablist(list, buttons, (b) => choose(b));
  const pick = (value) => {
    for (const item of items) {
      item.hidden = item.dataset[key] !== value;
      item.setAttribute("role", "tabpanel");
      item.setAttribute("aria-labelledby", buttons.find((b) => b.dataset[key] === item.dataset[key]).id);
    }
    for (const b of buttons) b.setAttribute("aria-controls", items.filter((el) => el.dataset[key] === b.dataset[key]).map((el, i) => (el.id ||= `${b.id}-panel-${i}`)).join(" "));
    mark(buttons.find((b) => b.dataset[key] === value));
  };
  const choose = (b) => {
    const value = b.dataset[key];
    if (key === "lang") { forVisit.set("va-lang", value); for (const p of pickers) if (p.key === key) p.pick(value); } else pick(value);
    quiet();
  };
  for (const b of buttons) b.addEventListener("click", () => choose(b));
  list.hidden = false;
  return { key, scope, buttons, pick, choose };
});
for (const p of pickers) {
  const last = p.key === "lang" && forVisit.get("va-lang");
  p.pick((p.buttons.find((b) => b.dataset.lang === last) || p.buttons[0]).dataset[p.key]);
}

// Page tabs: the address decides which section is shown, so links and the back button work.
const views = $$(".view"), pages = $$("nav a");
let byKey = null; // going to an address takes the focus away, so a tab reached with the keys gets it back
const markPage = tablist(document.querySelector(".pages"), pages, (a) => { byKey = a; location.hash = a.hash; });
pages.forEach((a, i) => { a.id = `page-${i}`; a.setAttribute("aria-controls", a.hash.slice(1)); });
for (const view of views) {
  view.setAttribute("role", "tabpanel");
  view.setAttribute("aria-labelledby", pages.find((a) => a.hash === "#" + view.id).id);
}
function show(event) {
  const target = document.getElementById(location.hash.slice(1));
  const view = target?.closest(".view") || views[0];
  for (const v of views) v.hidden = v !== view;
  markPage(pages.find((a) => a.hash === "#" + view.id));
  if (target && target !== view) {
    // A link to one card opens the small tabs that hold it.
    for (const p of pickers) {
      const holder = target.closest(`[data-${p.key}]`);
      if (holder && p.scope.contains(holder)) p.choose(p.buttons.find((b) => b.dataset[p.key] === holder.dataset[p.key]));
    }
    target.scrollIntoView();
  } else if (event || location.hash) scrollTo(0, 0);
  quiet();
  byKey?.focus({ preventScroll: true });
  byKey = null;
}
addEventListener("hashchange", show);
show();
