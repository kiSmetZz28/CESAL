import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


class Preprocessor(object):
    """Turns event sequences into fixed-length context windows (adapted from DeepCASE)."""

    def __init__(self, length, timeout, NO_EVENT=-1337):
        """length: context events per window; timeout: max seconds between a context
        event and its event; NO_EVENT: id that pads missing context."""
        self.context_length = length
        self.timeout        = timeout

        self.NO_EVENT = NO_EVENT

        self.REQUIRED_COLUMNS = {'timestamp', 'event', 'machine'}

    def sequence(self, data, verbose=False, desc='Loading', vocabulary=None):
        """Turn a DataFrame (timestamp, event, machine) into sequences.

        Returns (context, events, None, mapping). Events are numbered by their index in
        ``vocabulary`` (sorted event ids shared by all files of a data set; every event in
        ``data`` must be in it), and ``mapping`` translates indices back; index
        len(vocabulary) is the padding event that fills missing context.
        """
        if set(data.columns) & self.REQUIRED_COLUMNS != self.REQUIRED_COLUMNS:
            raise ValueError(
                "data must contain columns: {}".format(list(sorted(self.REQUIRED_COLUMNS)))
            )

        if vocabulary is None:
            vocabulary = np.unique(data['event'].values)
        else:
            missing = set(np.unique(data['event'].values)) - set(vocabulary)
            if missing:
                raise ValueError(f"{len(missing)} event ids are not in the shared vocabulary, "
                                 f"e.g. {sorted(missing)[:5]}")
        mapping = {i: event for i, event in enumerate(vocabulary)}

        if self.NO_EVENT in mapping.values():
            raise ValueError(
                "NO_EVENT ('{}') is also a valid Event ID".format(self.NO_EVENT)
            )

        mapping[len(mapping)] = self.NO_EVENT
        mapping_inverse = {v: k for k, v in mapping.items()}

        data['event'] = data['event'].map(mapping_inverse)

        events = torch.Tensor(data['event'].values).to(torch.long)

        context = torch.full(
            size       = (data.shape[0], self.context_length),
            fill_value = mapping_inverse[self.NO_EVENT],
        ).to(torch.long)

        data = data.sort_values(by='timestamp')

        machine_grouped = data.groupby('machine')
        if verbose: machine_grouped = tqdm(machine_grouped, desc=desc)

        for machine, events_ in machine_grouped:
            indices    = events_.index.values
            timestamps = events_['timestamp'].values
            events_    = events_['event'].values

            machine_context = np.full(
                (events_.shape[0], self.context_length),
                mapping_inverse[self.NO_EVENT],
                dtype = int,
            )

            for i in range(self.context_length):
                time_diff = timestamps[i+1:] - timestamps[:-i-1]
                timeout_mask = time_diff > self.timeout

                machine_context[i+1:, self.context_length-i-1] = np.where(
                    timeout_mask,
                    mapping_inverse[self.NO_EVENT],
                    events_[:-i-1],
                )

            machine_context = torch.Tensor(machine_context).to(torch.long)
            context[indices] = machine_context

        return context, events, None, mapping

    def text(self, path, verbose=False, desc='Loading', vocabulary=None):
        """Sequence a text file: one block per line, space-separated event ids (each
        event's context comes from the earlier events of its own line)."""
        events     = list()
        machines   = list()

        with open(path) as infile:
            for machine, line in enumerate(infile):
                for event in map(int, line.split()):
                    events  .append(event)
                    machines.append(machine)

        data = pd.DataFrame({
            'timestamp': np.arange(len(events)),
            'event'    : events,
            'machine'  : machines,
        })

        return self.sequence(data, verbose=verbose, desc=desc, vocabulary=vocabulary)


def text_vocabulary(paths):
    """Sorted event ids appearing in any of the given text files (one shared numbering)."""
    ids = set()
    for path in paths:
        with open(path) as infile:
            for line in infile:
                ids.update(map(int, line.split()))
    return np.array(sorted(ids))
