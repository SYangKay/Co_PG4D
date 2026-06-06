from jaxtyping import Float, Int64, Shaped
from torch import Tensor
from einops import reduce
import torch


def sample_discrete_distribution(
    pdf: Float[Tensor, "*batch bucket"],
    num_samples: int,
    eps: float = torch.finfo(torch.float32).eps,
):
# tuple[
#     Int64[Tensor, "*batch sample"],  # index
#     Float[Tensor, "*batch sample"],  # probability density
# ]
    *batch, bucket = pdf.shape
    normalized_pdf = pdf / (eps + reduce(pdf, "... bucket -> ... ()", "sum"))
    cdf = normalized_pdf.cumsum(dim=-1)
    samples = torch.rand((*batch, num_samples), device=pdf.device)
    index = torch.searchsorted(cdf, samples, right=True).clip(max=bucket - 1)
    return index, normalized_pdf.gather(dim=-1, index=index)


def gather_discrete_topk(
    pdf: Float[Tensor, "*batch bucket"],
    num_samples: int,
    eps: float = torch.finfo(torch.float32).eps,
):
    # tuple[
    #     Int64[Tensor, "*batch sample"],  # index
    #     Float[Tensor, "*batch sample"],  # probability density
    # ]
    normalized_pdf = pdf / (eps + reduce(pdf, "... bucket -> ... ()", "sum"))
    index = pdf.topk(k=num_samples, dim=-1).indices
    return index, normalized_pdf.gather(dim=-1, index=index)


import pointops_cuda
def farthest_point_sampling(scan, num_anchor):
    # scan: (N, 3), float32, cuda
    device = scan.device
    N = scan.shape[0]

    # single batch
    offset = torch.tensor([N], device=device, dtype=torch.int32)
    new_offset = torch.tensor([num_anchor], device=device, dtype=torch.int32)

    tmp = torch.full((N,), 1e10, device=device, dtype=torch.float32)
    idx = torch.empty((num_anchor,), device=device, dtype=torch.int32)

    pointops_cuda.furthestsampling_cuda(
        1,                  # batch size
        num_anchor,         # total sampled points
        scan.contiguous(),
        offset,
        new_offset,
        tmp,
        idx
    )
    return idx

class DistributionSampler:
    def sample(
        self,
        pdf: Float[Tensor, "*batch bucket"],
        deterministic: bool,
        num_samples: int,
    ):
    # tuple[
    #     Int64[Tensor, "*batch sample"],  # index
    #     Float[Tensor, "*batch sample"],  # probability density
    # ]
        """Sample from the given probability distribution. Return sampled indices and
        their corresponding probability densities.
        """
        if deterministic:
            index, densities = gather_discrete_topk(pdf, num_samples)
        else:
            index, densities = sample_discrete_distribution(pdf, num_samples)
        return index, densities

    def gather(
        self,
        index: Int64[Tensor, "*batch sample"],
        target: Shaped[Tensor, "..."],  # *batch bucket *shape
    ) -> Shaped[Tensor, "..."]:  # *batch *shape
        """Gather from the target according to the specified index. Handle the
        broadcasting needed for the gather to work. See the comments for the actual
        expected input/output shapes since jaxtyping doesn't support multiple variadic
        lengths in annotations.
        """
        bucket_dim = index.ndim - 1
        while len(index.shape) < len(target.shape):
            index = index[..., None]
        broadcasted_index_shape = list(target.shape)
        broadcasted_index_shape[bucket_dim] = index.shape[bucket_dim]
        index = index.broadcast_to(broadcasted_index_shape)

        # Add the ability to broadcast.
        if target.shape[bucket_dim] == 1:
            index = torch.zeros_like(index)

        return target.gather(dim=bucket_dim, index=index)
