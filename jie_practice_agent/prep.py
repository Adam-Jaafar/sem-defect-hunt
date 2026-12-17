"""Coat the sample once at the start, so that it does not charge.

Why (track-short, 17 December, 06:20): where the beam has been, the bare chip keeps a sharp print of its own wires. It grows with every picture and does
not blur with focus: the wires were still visible 170 um out of focus, while a particle in the same pictures was blurred as it should. Every focus
and stigmator scan at one place therefore measured the print. The stigmators came out near 1 (from the particle: about .4) and all later pictures were
blurred. The drift of the picture comes from the same charge. The simulator offers none, au (10 nm), pt (5 nm) and c (20 nm), only while vented.
Carbon is light, so the back-scattered picture of the wires should change least. Not yet tried on the server.

A team member measured on the sandbox: vent, coat, pump, beam on = 4 writes, 10.5 s, focus moves .3 um, no charging afterwards."""
MATERIAL = 'c'


def _until(session, ok, first, limit):
    """Wait `first` seconds, then in short steps, until ok(read-outs). Returns (reached, read-outs)."""
    ro, t = session.wait(first)['readouts'], first
    while not ok(ro) and t < limit:
        ro, t = session.wait(.5)['readouts'], t + .5
    return bool(ok(ro)), ro


def _act(session, name, ok):
    """Press a button. After a lost or refused reply the read-outs decide, and it is pressed only once more."""
    for last in (False, True):
        try:
            return session.act(name)
        except Exception:
            if ok(session.readouts()):
                return None
            if last:
                raise


def coat(session, material=MATERIAL, note=print):
    """Returns dict(ok, coat, why, charging). Whatever happens, the chamber is pumped and the beam is on again at the end, or it raises."""
    ro = session.readouts()
    if ro.get('coat') not in (None, 'none'):
        return dict(ok=True, coat=ro['coat'], why='was coated')
    vented, vac = (lambda r: r.get('vacuum') == 'vented'), (lambda r: r.get('vacuum') == 'vac')
    on = lambda r: r.get('beam') is not False and float(r.get('beamLevel', 1) or 0) >= .99
    why = None
    try:
        _act(session, 'vent', vented)
        if not _until(session, vented, 3., 60.)[0]:
            why = 'the chamber did not vent'
        else:
            session.set(coat=material)
            done, ro = _until(session, lambda r: r.get('coat') == material, .2, 10.)
            why = None if done else 'the coat was refused'
    except Exception as e:
        why = f'{type(e).__name__}: {e}'
    ro = session.readouts()                                      # back to a working microscope in any case
    if not vac(ro):
        _act(session, 'pump', vac)
        if not _until(session, vac, 7., 120.)[0]:
            raise RuntimeError('the chamber did not pump down')
    if not on(session.readouts()):
        _act(session, 'beamOn', lambda r: r.get('beam') is True)
        if not _until(session, on, .5, 30.)[0]:
            raise RuntimeError('the beam did not come back')
    ro = session.wait(1.)['readouts']
    out = dict(ok=ro.get('coat') == material, coat=ro.get('coat'), why=why, charging=ro.get('charging'))
    note(f"  coat: {out['coat']}" + (f' ({why})' if why else ''))
    return out
