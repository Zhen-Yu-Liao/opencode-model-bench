// A minimal DOM, enough to run the dashboard's drawing code in Node and catch errors it would show in a browser.
class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.style = {}; this.textContent = ""; }
  append(...items) { for (const i of items) this.children.push(i); }
  appendChild(i) { this.children.push(i); return i; }
  replaceChildren(...items) { this.children = [...items]; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  insertRow() { const r = new Node("tr"); r.insertCell = () => r.appendChild(new Node("td")); return this.appendChild(r); }
  createTHead() { return this.appendChild(new Node("thead")); }
  closest() { return null; }
  get offsetWidth() { return 100; }
}
const ids = {};
globalThis.innerWidth = 1200;
globalThis.document = {
  getElementById: (id) => (ids[id] ??= new Node(id)),
  createElement: (tag) => new Node(tag),
  createElementNS: (_, tag) => new Node(tag),
  addEventListener: () => {},
};
const errors = [];
console.error = (...args) => errors.push(args.map(String).join(" "));
process.on("exit", () => {
  const count = (n) => n.children.reduce((s, c) => s + (c instanceof Node ? count(c) : 0), 1);
  process.stdout.write(JSON.stringify({ errors, legend: ids.legend?.children.length, nodes: count({ children: Object.values(ids) }) }));
});
