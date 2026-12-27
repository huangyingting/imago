"""Model-family backends behind one narrow render seam.

A backend owns everything that depends on a model family: model classes,
latent format, conditioning, adapter key mapping, and the sampling protocol.
Its ``<id>_contract`` module declares the :class:`BackendDescriptor`
(tasks, features, capabilities, presets, checkpoint signature, compiler and
runtime) and its runtime module implements :class:`ModelBackend`;
``descriptors`` lists the built-in descriptors. Planning, jobs, validation,
finishing and persistence read only the descriptor (through ``registry``) and
talk to the runtime through :class:`ModelBackend`. They never import a
family's own modules (``<id>``, ``<id>_*``) or its model classes in
``imago.models``; ``tests/backends/test_backends.py`` enforces this for orchestration.
"""
