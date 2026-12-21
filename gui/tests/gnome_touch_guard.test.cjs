// Exercise the real extension with GNOME's stage/signal interface simulated.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class GestureAction {
    constructor() { this.handlers = new Map(); this.nextId = 0; }
    connect(signal, callback) {
        assert.equal(signal, 'gesture-begin');
        this.handlers.set(++this.nextId, callback);
        return this.nextId;
    }
    disconnect(id) { assert.ok(this.handlers.delete(id)); }
    begin() { return [...this.handlers.values()].every(callback => callback()); }
}
const topEdge = new GestureAction();
const actions = [topEdge, {}];
const display = { focus_window: null };
let timer, exported, removed = false, unexported = false;
const context = vm.createContext({
    imports: { gi: {
        Clutter: { GestureAction },
        GLib: {
            PRIORITY_DEFAULT: 0, SOURCE_CONTINUE: true,
            timeout_add_seconds: (_priority, _seconds, callback) => { timer = callback; return 1; },
            source_remove: () => { removed = true; },
        },
        Gio: {
            DBus: { session: {} },
            DBusExportedObject: { wrapJSObject: (_xml, object) => {
                exported = object;
                return { export() {}, unexport() { unexported = true; } };
            } },
        },
    } },
    global: { stage: { get_actions: () => actions }, display },
});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
const extension = context.init();
extension.enable();
assert.equal(exported.Ready(), true);
assert.equal(topEdge.begin(), true);
display.focus_window = { get_wm_class: () => 'enaible2-gui' };
assert.equal(topEdge.begin(), false, 'GNOME must not unfullscreen the inspection app');
const appSwitch = new GestureAction();
actions.push(appSwitch);
timer();
assert.equal(appSwitch.begin(), false, 'newly registered shell gestures are protected too');
timer();
assert.equal(appSwitch.handlers.size, 1, 'do not attach duplicate handlers');
display.focus_window = { get_wm_class: () => 'Gnome-terminal' };
assert.equal(topEdge.begin(), true, 'keyboard maintenance focus restores desktop gestures');
display.focus_window = null;
assert.equal(appSwitch.begin(), true, 'exiting the GUI restores the desktop');
extension.disable();
assert.equal(topEdge.handlers.size, 0);
assert.equal(appSwitch.handlers.size, 0);
assert.ok(removed && unexported);
console.log('GNOME touch guard passed');
