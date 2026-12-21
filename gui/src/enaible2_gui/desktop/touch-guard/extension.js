/* exported init */
// GNOME Shell 3.36 (JetPack 5) through 42 (JetPack 6), using the legacy extension API.
const { Clutter, Gio, GLib } = imports.gi;

const IFACE = '<node><interface name="org.enaible2.TouchGuard">' +
    '<method name="Ready"><arg type="b" direction="out"/></method>' +
    '</interface></node>';

class TouchGuard {
    enable() {
        this._handlers = new Map();
        this._attachGestures();
        // Other extensions can register stage gestures after ours has loaded.
        this._timer = GLib.timeout_add_seconds(GLib.PRIORITY_DEFAULT, 1, () => {
            this._attachGestures();
            return GLib.SOURCE_CONTINUE;
        });
        this._bus = Gio.DBusExportedObject.wrapJSObject(IFACE, {
            Ready: () => this._handlers.size > 0,
        });
        this._bus.export(Gio.DBus.session, '/org/enaible2/TouchGuard');
    }

    _isInspectionWindow() {
        const window = global.display.focus_window;
        const wmClass = window ? (window.get_wm_class() || '').toLowerCase() : '';
        return wmClass === 'enaible2-gui';
    }

    _attachGestures() {
        for (const action of global.stage.get_actions()) {
            if (!(action instanceof Clutter.GestureAction) || this._handlers.has(action))
                continue;
            // Returning false cancels recognition before GNOME can unfullscreen,
            // change apps or open its keyboard. Qt's own touch events stay intact.
            const id = action.connect('gesture-begin', () => !this._isInspectionWindow());
            this._handlers.set(action, id);
        }
    }

    disable() {
        if (this._timer)
            GLib.source_remove(this._timer);
        this._timer = 0;
        if (this._bus)
            this._bus.unexport();
        this._bus = null;
        for (const [action, id] of this._handlers)
            action.disconnect(id);
        this._handlers.clear();
    }
}

function init() {
    return new TouchGuard();
}
