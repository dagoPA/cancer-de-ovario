import torch


class PrefetchLoader:
    """
    A class for prefetching data in a loader for efficient data loading.

    Args:
        loader (iterable): The loader to prefetch data from.

    Attributes:
        loader (iterable): The loader to prefetch data from.
        stream (torch.cuda.Stream): The CUDA stream for asynchronous data loading.
        next_input (Tensor): The next input data to be loaded.
        next_target (Tensor): The next target data to be loaded.

    Methods:
        preload: Preloads the next input and target data.
        __iter__: Returns the iterator object itself.
        __next__: Returns the next input and target data.

    """
    def __init__(self, loader):
        self.loader = iter(loader)
        self.stream = torch.cuda.Stream()
        self.preload()

    def preload(self):
        try:
            self.next_input, self.next_target = next(self.loader)
        except StopIteration:
            self.next_input = None
            self.next_target = None
            return
        with torch.cuda.stream(self.stream):
            self.next_input = self.next_input.cuda(non_blocking=True)
            self.next_target = torch.from_numpy(self.next_target).cuda(non_blocking=True)

    def __iter__(self):
        return self

    def __next__(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        input = self.next_input
        target = self.next_target
        if input is None:
            raise StopIteration
        self.preload()
        return input, target