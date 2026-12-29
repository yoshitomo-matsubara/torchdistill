torchdistill CLI
================

Checkpoint
----------

Use ``torchdistill ckpt`` to inspect, extract, filter or compare local PyTorch
checkpoints. The command runs on CPU and does not require a model definition
for standard torchdistill checkpoints.

After installing torchdistill, run the following command to list the available
subcommands. Append ``--help`` to any subcommand for its options.

.. code-block:: console

   $ torchdistill ckpt --help

From a uv-managed checkout, use ``uv run torchdistill ckpt --help``.

.. warning::

   Restricted loading is enabled by default and supports ``argparse.Namespace``.
   If a checkpoint contains custom objects, use ``--trusted`` only when you
   trust its source. This enables unrestricted pickle loading, which can
   execute arbitrary code. For ``diff``, the flag applies to both files.

Default checkpoint keys
~~~~~~~~~~~~~~~~~~~~~~~

``torchdistill.common.main_util.save_ckpt()`` writes a dictionary with five
top-level keys. Use these names with ``--key``, ``--keys`` or ``--keep``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Saved value
   * - ``model``
     - The full state dict of the model passed to ``save_ckpt()``, including
       learned parameters and persistent buffers. In a distillation run,
       this is typically the student model.
   * - ``optimizer``
     - The optimizer's state dict, including parameter groups and any
       per-parameter state, such as momentum buffers.
   * - ``lr_scheduler``
     - The learning rate scheduler's state dict, including its progress
       through the schedule. The key is present even when no scheduler
       is used, in which case its value is ``None``.
   * - ``best_value``
     - The best metric value supplied by the training script, such as
       the highest validation accuracy seen so far.
   * - ``args``
     - The arguments passed to ``save_ckpt()``, typically an
       ``argparse.Namespace`` containing the training script's command-line options.

Custom checkpoints may use different keys. Run ``inspect`` to see which
keys are available in your file.

Inspect a checkpoint
~~~~~~~~~~~~~~~~~~~~

List the top-level keys, then inspect the model's parameter and buffer names,
shapes and data types.

.. code-block:: console

   $ torchdistill ckpt inspect --src checkpoint.pt
   $ torchdistill ckpt inspect --src checkpoint.pt --key model

The file size includes serialization overhead. The tensor byte count sums
logical tensor sizes and can count shared storage more than once.

Extract components
~~~~~~~~~~~~~~~~~~

Use a destination directory to save each top-level value as ``<key>.pt``.
For a standard checkpoint, this creates ``model.pt``, ``optimizer.pt``,
``lr_scheduler.pt``, ``best_value.pt`` and ``args.pt``. Entries with a value
of ``None`` are included. Use ``--keys`` to select a subset.

.. code-block:: console

   $ torchdistill ckpt extract --src checkpoint.pt --dst extracted
   $ torchdistill ckpt extract --src checkpoint.pt --dst selected --keys model optimizer

With singular ``--key``, specify a file path. The following command saves the
raw model state dict to ``weights.pt``, ready for ``model.load_state_dict()``.

.. code-block:: console

   $ torchdistill ckpt extract --src checkpoint.pt --key model --dst weights.pt

Strip components
~~~~~~~~~~~~~~~~

Use ``strip`` to write a single checkpoint dictionary. Choose ``--keys`` to remove
entries or ``--keep`` to retain only the listed entries. Keep the original
checkpoint if you plan to resume training.

.. code-block:: console

   $ torchdistill ckpt strip --src checkpoint.pt --dst small.pt --keys optimizer lr_scheduler
   $ torchdistill ckpt strip --src checkpoint.pt --dst release.pt --keep model best_value

Both ``extract`` and ``strip`` create missing directories and print the paths
written. Existing outputs require ``--overwrite``. Neither command replaces the
source or writes through a destination symlink. A disk error during extraction
can leave some completed files in the output directory.

Compare checkpoints
~~~~~~~~~~~~~~~~~~~

Use ``diff`` to compare keys, sequence lengths, types, tensor shapes and dtypes
recursively. Add ``--values`` to check exact equality of tensor and scalar
values. Both files must fit in CPU memory together.

.. code-block:: console

   $ torchdistill ckpt diff --src before.pt after.pt
   $ torchdistill ckpt diff --src before.pt after.pt --key model --values

The exit code is 0 for a match, 1 for differences and 2 for errors.
