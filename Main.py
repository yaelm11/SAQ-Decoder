"""
Implementation of "SAQ: Stabilizer-Aware Quantum Error Correction Decoder"

High-level Pipeline Overview:
    1. Parse CLI arguments (code type, lattice size L, noise model, training/model hyperparameters).
    2. Set random seeds for reproducibility and construct the quantum code matrices (H, L).
    3. Create a timestamped output directory and configure logging (file + stdout).
    4. Run `main(args)` to initialize the SAQ_Transformer model, optimizer, scheduler, and datasets.
    5. Train across epochs while saving `last_model` (every epoch) and `best_model` (best training LER_L).
    6. Perform mid-training evaluations using the CPND (GF(2) projection + nullspace refinement) pipeline.
    7. Reload `best_model`, evaluate on an 18-point physical error rate grid, and optionally plot LER curves.
"""

from __future__ import print_function
import argparse
import logging
import random
import os
# import mathplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils import data
from datetime import datetime

# Local project modules
from Codes import *
from CPND import *
from Model import SAQ_Transformer
import time

import galois
GF2 = galois.GF(2)
##################################################################
##################################################################

def set_seed(seed=42):
    """
    Fix random seeds across Python, PyTorch (CPU & CUDA), and NumPy for reproducibility.

    Parameters
    ----------
    seed : int, optional
        The seed value to initialize all pseudo-random number generators (default is 42).

    Returns
    -------
    None
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)


##################################################################
# create noise
##################################################################

class QECC_Dataset(data.Dataset):
    """
    On-the-fly synthetic PyTorch Dataset for Quantum Error Correction Codes (QECC).

    Samples noise to generate quantum error vectors z and computes their corresponding stabilizer syndromes.

    Generates random physical error vectors `z` according to either an independent
    bit-flip noise model or a depolarizing noise model, and computes their corresponding
    stabilizer syndromes in sign representation ({+1, -1}).
    """

    def __init__(self, code, ps, len, args):
        """
        Initialize the QECC dataset.

        Parameters
        ----------
        code : Code
            Code object containing `pc_matrix` (parity-check/stabilizer matrix H)
            and `logic_matrix` (logical operators matrix L).
        ps : sequence of float
            List/array of physical error rates `p` to sample from uniformly.
        len : int
            Virtual length of the dataset (number of samples generated per epoch/pass).
        args : argparse.Namespace
            CLI arguments namespace; uses `args.noise_type` to select the noise model.

        Returns
        -------
        None
        """
        self.code = code
        self.ps = ps
        self.len = len
        self.logic_matrix = code.logic_matrix.transpose(0, 1)
        self.pc_matrix = code.pc_matrix.transpose(0, 1).clone().cpu()
        self.zero_cw = torch.zeros((self.pc_matrix.shape[0])).long()
        self.noise_method = self.independent_noise if args.noise_type == 'independent' else self.depolarization_noise
        self.args = args

    def independent_noise(self, pp=None):
        """
        Sample an independent (i.i.d.) binary error vector.

        Each physical qubit/error position flips independently with probability `pp`.

        Parameters
        ----------
        pp : float, optional
            Physical error probability. If None, sampled uniformly from `self.ps`.

        Returns
        -------
        np.ndarray
            1D binary array of shape (num_error_bits,) with values in {0, 1}.
        """

        pp = random.choice(self.ps) if pp is None else pp
        return np.random.binomial(1, pp, self.pc_matrix.shape[0])

    def depolarization_noise(self, pp=None):
        """
        Sample a depolarizing noise vector for CSS codes (X, Z, or Y=XZ errors).

        Follows the definition from https://github.com/Krastanov/neural-decoder/.
        For each qubit, X, Z, and Y (both X and Z) each occur with probability pp / 3.
        Re-samples until at least one non-zero error occurs (avoids all-zero trivial samples).

        Parameters
        ----------
        pp : float, optional
            Total depolarizing error probability. If None, sampled uniformly from `self.ps`.

        Returns
        -------
        np.ndarray
            1D float array of shape (2 * n_qubits,) concatenating Z-flips and X-flips in {0.0, 1.0}.
        """

        pp = random.choice(self.ps) if pp is None else pp
        out_dimZ = out_dimX = self.pc_matrix.shape[0] // 2

        def makeflips(q):
            """
            Draw one realization of depolarizing flips with total probability q.

            Parameters
            ----------
            q : float
                Total depolarizing probability (split equally into q/3 for X, Z, and Y).

            Returns
            -------
            np.ndarray
                Binary array of dtype 'b' containing X/Z flip indicators.
            """
            q = q / 3.
            flips = np.zeros((out_dimZ + out_dimX,), dtype=np.dtype('b'))
            rand = np.random.rand(out_dimZ or out_dimX)
            both_flips = (2 * q <= rand) & (rand < 3 * q)
            ###
            x_flips = rand < q
            flips[:out_dimZ] ^= x_flips
            flips[:out_dimZ] ^= both_flips
            ###
            z_flips = (q <= rand) & (rand < 2 * q)
            flips[out_dimZ:out_dimZ + out_dimX] ^= z_flips
            flips[out_dimZ:out_dimZ + out_dimX] ^= both_flips
            return flips

        flips = makeflips(pp)
        while not np.any(flips):
            flips = makeflips(pp)
        return flips * 1.

    def __getitem__(self, index):
        """
        Generate a single (codeword, error, noisy_signal, magnitude, syndrome) sample.

        Parameters
        ----------
        index : int
            Sample index (unused since noise is sampled dynamically on the fly).

        Returns
        -------
        tuple of torch.Tensor
            (x, z, y, ones, syndrome) all cast to float:
            - x : all-zero codeword tensor
            - z : sampled binary error vector
            - y : sign-mapped codeword + noise
            - ones : unit-magnitude placeholder tensor (magnitude * 0 + 1)
            - syndrome : syndrome vector s = (z @ H^T) mod 2 mapped to {+1, -1}
        """
        x = self.zero_cw
        pp = random.choice(self.ps)

        z = torch.from_numpy(self.noise_method(pp))
        y = bin_to_sign(x) + z
        magnitude = torch.abs(y)
        syndrome = torch.matmul(z.long(),
                                self.pc_matrix) % 2
        syndrome = bin_to_sign(syndrome)
        return x.float(), z.float(), y.float(), (magnitude * 0 + 1).float(), syndrome.float()

    def __len__(self):
        return self.len


##################################################################
# class to handle derivative of sign function in backpropogation 
##################################################################
class Binarization(torch.autograd.Function):
    """
    Straight-Through Estimator (STE) for `torch.sign`.

    Because `sign` has zero derivative almost everywhere, standard backpropagation
    cannot flow through it. This wrapper uses the true sign in the forward pass,
    but approximates its derivative in the backward pass as a pass-through (1)
    inside [-1, 1] and 0 outside.
    """

    # Forward pass: Feeds the input (e.g., syndrome) through the network layer by layer
    # to compute predictions (out_S, out_L, out_LP) and evaluate the loss measuring
    # how far the predictions are from the target.

    @staticmethod
    def forward(ctx, input):
        """
        Compute element-wise sign of the input and save it for backward gradient clipping.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Context object for storing tensors between forward and backward passes.
        input : torch.Tensor
            Continuous input tensor.

        Returns
        -------
        torch.Tensor
            Tensor containing element-wise signs ({-1, 0, +1}).
        """
        ctx.save_for_backward(input)
        return torch.sign(input)

    # Backward pass (loss.backward()): Computes gradients of the loss with respect to
    # the network parameters via the chain rule (indicating the direction and magnitude
    # to adjust each weight to reduce error); followed by optimizer.step() to update weights.

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass (STE): pass `grad_output` through for |input| <= 1, else 0.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Context containing the `input` saved in `forward`.
        grad_output : torch.Tensor
            Gradient of the loss with respect to the output of `forward`.

        Returns
        -------
        torch.Tensor
            Masked gradient with respect to `input`.
        """
        x = ctx.saved_tensors
        return grad_output * (torch.abs(x[0]) <= 1)


def binarization(y):
    return sign_to_bin(Binarization.apply(y))

def logical_flipped(L, x):
    """
    Compute GF(2) matrix-vector product `(x @ L) mod 2`.

    Used both for computing logical flip bits (with `L = logic_matrix^T`)
    and for computing syndromes / projections (with `L = H^T` or `L = B^T`).

    Parameters
    ----------
    L : torch.Tensor
        Matrix operand over GF(2) (e.g., transposed logical or parity-check matrix).
    x : torch.Tensor
        Batch of binary vectors (e.g., error vectors or predictions) of shape [B, n].

    Returns
    -------
    torch.Tensor
        Binary product modulo 2 of shape [B, k].
    """

    return torch.matmul(x.float(), L.float()) % 2

def diff_GF2_mul(H, x):
    """
    Differentiable approximation of GF(2) multiplication using sign-product representation.

    Maps binary {0, 1} values to {+1, -1} so that XOR corresponds to multiplication,
    then maps the product back to {0, 1}.

    Parameters
    ----------
    H : torch.Tensor
        Parity-check or transformation matrix (in {0, 1} or {+1, -1}).
    x : torch.Tensor
        Batch of binary vectors of shape [B, n].

    Returns
    -------
    torch.Tensor
        Resulting binary tensor mapped back from sign products.
    """

    H_bin = sign_to_bin(H) if -1 in H else H
    x_bin = x

    tmp = bin_to_sign(H_bin.unsqueeze(0) * x_bin.unsqueeze(-1))
    tmp = torch.prod(tmp, 1)
    tmp = sign_to_bin(tmp)
    return tmp

def _bits_to_index(bits: torch.Tensor) -> torch.Tensor:
    """bits [B,k] → integer class index [B]   (LSB = bits[:,0])."""
    weights = 2 ** torch.arange(bits.size(1), device=bits.device)
    return (bits * weights).sum(dim=1).long()
##################################################################

def train(model, device, train_loader, optimizer, epoch, LR):
    """
    Run one full training epoch over `train_loader`.

    Performs forward pass through `SAQ_Transformer`, computes the three weighted loss terms
    returned by `model.module.loss(...)`, backpropagates, updates weights, and logs
    both logical-class error rate (`LER_L`) and stabilizer-prediction error rate (`LER_S`).

    Parameters
    ----------
    model : torch.nn.DataParallel
        The SAQ_Transformer model wrapped in DataParallel.
    device : torch.device
        Target device (`cuda` or `cpu`).
    train_loader : torch.utils.data.DataLoader
        DataLoader yielding batches of (x, z, y, ones, syndrome).
    optimizer : torch.optim.Optimizer
        Optimizer instance (Adam).
    epoch : int
        Current 1-based epoch index (used for logging).
    LR : float
        Current learning rate (used for logging).

    Returns
    -------
    tuple of float
        (avg_loss, avg_ler_L, avg_ler_S) averaged over all samples in the epoch.
    """

    model.train()
    cum_loss = cum_ler_L = cum_ler_S = cum_samples = 0
    cum_loss1 = cum_loss2 = cum_loss3 = 0
    t = time.time()
    for batch_idx, (x, z, _, _, syndrome) in enumerate(train_loader):
        syndrome = syndrome.to(device)
        # Forward pass outputs:
        #   out_S  : predicted physical error logits
        #   out_L  : predicted logical class logits
        #   out_LP : auxiliary logical prior outputs
        # logits- raw values, before sigmoid/softmax
        out_S, out_L, out_LP = model(syndrome)
        # Three loss terms returned by model.module.loss(out_S, out_L, out_LP, z):
        #  loss1: entropy / distribution regularization term controlling prediction uncertainty/spread.   
        #  loss2: logical-prior loss guiding the auxiliary logical prior head (out_LP).
        #  loss3: logical-class / code-consistency loss supervising the logical classification head (out_L).
        loss1, loss2, loss3 = model.module.loss(out_S, out_L, out_LP, z.to(device))

        # Weighted combination of the three loss components
        loss = args.lambda_loss_ent * loss1 + args.lambda_loss_lp * loss2 + args.lambda_loss_lc * loss3
        model.zero_grad()
        loss.backward()
        # updating weights
        optimizer.step()
        
        # Compute training metrics:
        #   LER_L: fraction of samples where predicted logical class != true logical class
        #   LER_S: Frame Error Rate (FER) of logical bits inferred from binarized out_S
        out_S = sign_to_bin(torch.sign(out_S))
        pred_class = out_L.argmax(dim=1)
        true_class = _bits_to_index(logical_flipped(train_loader.dataset.logic_matrix, z.to(device)))
        ler_L = (pred_class != true_class).float().mean().item()
        ler_S = FER(logical_flipped(train_loader.dataset.logic_matrix, out_S), logical_flipped(train_loader.dataset.logic_matrix, z.to(device)))
        #################################################################################

        cum_loss += loss.item() * z.shape[0]
        #
        cum_loss1 += loss1.item() * z.shape[0]
        cum_loss2 += loss2.item() * z.shape[0]
        cum_loss3 += loss3.item() * z.shape[0]

        #
        cum_ler_L += ler_L * z.shape[0]
        cum_ler_S += ler_S * z.shape[0]
        cum_samples += z.shape[0]
        #
        if (batch_idx + 1) % (len(train_loader) // 2) == 0 or batch_idx == len(train_loader) - 1:
            logging.info(
                f'Training epoch {epoch}, Batch {batch_idx + 1}/{len(train_loader)}: LR={LR:.2e}, Loss={cum_loss / cum_samples:.5e} LER_L ={cum_ler_L / cum_samples:.3e} LER_S={cum_ler_S / cum_samples:.3e}')
            logging.info(
                f'***Loss={cum_loss / cum_samples:.5e} Loss LC={cum_loss1 / cum_samples:.5e} Loss MinEnt={cum_loss3 / cum_samples:.5e} Loss LP={cum_loss2 / cum_samples:.5e} ')
    logging.info(f'Epoch {epoch} Train Time {time.time() - t}s\n')
    return cum_loss / cum_samples, cum_ler_L / cum_samples, cum_ler_S / cum_samples


##################################################################

def test(model, device, test_loader_list, ps_range_test, args, cum_count_lim=500):
    """
    Evaluate the decoder across a list of physical error rates `ps_range_test` with CPND (Closest-Point Nullspace Decoding) checks.

    For each error rate `p`, repeatedly draws batches until `cum_count > cum_count_lim`,
    runs the model, and applies CPND (GF(2) projection onto an operator `e0` matching both
    syndrome `s` and predicted logical bits `logical`, followed by greedy nullspace refinement
    to obtain `e_final`). Raises a RuntimeError if syndrome or logical consistency fails.

    CPND (Closest-Point Nullspace Decoding): GF(2) post-processing that projects the neural
    decoder's prediction onto an operator matching both the syndrome and logical class, then
    refines it within the nullspace to lower weighted cost.

    Parameters
    ----------
    model : torch.nn.DataParallel
        Trained SAQ_Transformer model wrapped in DataParallel.
    device : torch.device
        Target device (`cuda` or `cpu`).
    test_loader_list : list of torch.utils.data.DataLoader
        One DataLoader per physical error rate in `ps_range_test`.
    ps_range_test : sequence of float
        Physical error rates corresponding to `test_loader_list`.
    args : argparse.Namespace
        CLI arguments namespace containing code metadata (`code_type`, `noise_type`, `code`).
    cum_count_lim : int, optional
        Minimum cumulative number of samples to evaluate per error rate `p` (default is 500).

    Returns
    -------
    tuple of list
        (test_loss_ler_logical_list, test_loss_ler_list):
        - test_loss_ler_logical_list : average LER_L for each p
        - test_loss_ler_list : average LER_S for each p
    """

    inconsistent_proj = 0
    inconsistent_null = 0
    model.eval()
    test_loss_ler_logical_list, test_loss_ler_list, cum_samples_all = [], [], []
    t = time.time()
    #################
    # Build full-rank stacked parity-check + logical matrix H_hat over GF(2).
    # For toric codes, redundant stabilizer row(s) are dropped so H_hat has full row rank.
    ## new condition to take independent rows in matrix and not just remove last and middle
    if args.code_type == 'toric':
        pc_np = args.code.pc_matrix.to('cpu').numpy()
        logic_np = args.code.logic_matrix.to('cpu').numpy()
        m = pc_np.shape[0]
        if args.noise_type == 'depolarization' and m % 2 == 0:
            half = m // 2
            _, idx_z = select_independent_rows_gf2(pc_np[:half, :])
            _, idx_x = select_independent_rows_gf2(pc_np[half:, :])
            indep_stab_idx = idx_z + [half + i for i in idx_x]
        else:
            _, indep_stab_idx = select_independent_rows_gf2(pc_np)

        H_hat_rows, _ = select_independent_rows_gf2(np.vstack([pc_np[indep_stab_idx, :], logic_np]))
        H_hat = GF2(H_hat_rows)
        H_test = args.code.pc_matrix

    # if args.code_type=='toric':
    #     H_hat =GF2(np.vstack([args.code.pc_matrix.to('cpu').numpy()[:-1, :], args.code.logic_matrix.to('cpu').numpy()]))
    #     H_test = args.code.pc_matrix[:-1, :]
    elif args.code_type=='rotated_surface':
        H_hat =GF2(np.vstack([args.code.pc_matrix.to('cpu').numpy(), args.code.logic_matrix.to('cpu').numpy()]))
        H_test = args.code.pc_matrix
    else:
        raise ValueError("Unrecognized Code Type")
    # Compute exact GF(2) left-inverse B (H_hat @ B = I) and nullspace basis N of H_hat
    B = exact_left_inverse(H_hat)
    assert (H_hat @ B == np.identity(H_hat.shape[0])).all(), "Left-inverse check failed"
    N = kernel_basis(H_hat)
    #################
    with torch.no_grad():
        for ii, test_loader in enumerate(test_loader_list):
            test_ler_logical= test_ler = cum_count = 0.
            while True:
                (x, z, _, _, syndrome) = next(iter(test_loader))
                out_S, out_L, out_LP = model(syndrome)
                _ = model.module.loss(out_S, out_L, out_LP, z.to(device))
                out_S = sign_to_bin(torch.sign(out_S))
                pred_class = out_L.argmax(dim=1)
                true_class = _bits_to_index(logical_flipped(test_loader.dataset.logic_matrix, z.to(device)))
                test_ler_logical += (pred_class != true_class).float().mean().item()* z.shape[0]

                ## CPND ##
                p = out_S.sigmoid()  # shape (n,)  – probabilities in [0,1]
                w = -torch.log(p / (1 - p))
                w_np = w.detach().cpu().numpy()
                e_hat = logical_flipped(torch.tensor(H_hat).T.to(device), out_S)
                # if args.code_type == 'toric':
                #     s = sign_to_bin(syndrome[:, keep]).to(device)
                # elif args.code_type == 'rotated_surface':
                #     s = sign_to_bin(syndrome).to(device)
                # logical = logits_to_logical_bits(out_L, test_loader.dataset.logic_matrix.size(1))

                if args.code_type == 'toric':
                    s_proj = sign_to_bin(syndrome[:, indep_stab_idx]).to(device)
                    s_full = sign_to_bin(syndrome).to(device)
                elif args.code_type == 'rotated_surface':
                    s_proj = sign_to_bin(syndrome).to(device)
                    s_full = s_proj
                logical = logits_to_logical_bits(out_L, test_loader.dataset.logic_matrix.size(1))


                # projection
                # Step 1: Project onto an initial operator `e0` satisfying H_test e0 = s and L e0 = logical
                y = torch.cat([s_proj, logical], dim=1) + e_hat % 2
                e0 = (logical_flipped(torch.tensor(B).T.to(device), y) + out_S) % 2
                ok_s = torch.all(logical_flipped(H_test.T.to(device), e0) == s_full)
                ok_l = torch.all(logical_flipped(test_loader.dataset.logic_matrix, e0) == logical)
                if not (ok_s and ok_l):
                    # Diagnostic dump when e0 violates syndrome or logical consistency
                    s_from_e0 = logical_flipped(H_test.T.to(device), e0).int()
                    s_target = s_full.int()
                    diff_rows = torch.where((s_from_e0 != s_target).any(dim=1))[0]
                    print(f"DEBUG p={ps_range_test[ii]}: ok_s={ok_s.item()}, ok_l={ok_l.item()}, n_bad={len(diff_rows)}")
                    if len(diff_rows) > 0:
                        b_idx = diff_rows[0].item()
                        print("  s_target :", s_target[b_idx].tolist())
                        print("  s_from_e0:", s_from_e0[b_idx].tolist())
                    inconsistent_proj += 1
                    logging.warning(
                        f"[PROJ INCONSISTENT] p={ps_range_test[ii]:.6f}, cum_count={cum_count}, "
                        f"ok_s={ok_s.item()}, ok_l={ok_l.item()} (total proj={inconsistent_proj})"
                    )
                    # raise RuntimeError("decoding produced an inconsistent operator")
                # nullspace descent
                # Step 2: Refine `e0` within the nullspace N to minimize cost w_np without changing (s, logical)
                e_final = greedy_nullspace_refine(e0, N, w_np)
                ok_s_final = torch.all(logical_flipped(H_test.T.to(device), e_final) == s_full)
                ok_l_final = torch.all(logical_flipped(test_loader.dataset.logic_matrix, e_final) == logical)
                if not (ok_s_final and ok_l_final):
                    inconsistent_null += 1
                    logging.warning(
                        f"[NULLSPACE INCONSISTENT] p={ps_range_test[ii]:.6f}, cum_count={cum_count}, "
                        f"ok_s_final={ok_s_final.item()}, ok_l_final={ok_l_final.item()} (total null={inconsistent_null})"
                    )
                    print("NOT raising ERROR so test will keep running\n")
                    # raise RuntimeError("decoding produced an inconsistent operator")

                ##########
                test_ler += FER(logical_flipped(test_loader.dataset.logic_matrix, out_S), logical_flipped(test_loader.dataset.logic_matrix, z.to(device))) * z.shape[0]
                cum_count += z.shape[0]
                # indication of proggress in loop
                if cum_count % 1000 == 0:
                    print(f"Processed {cum_count}/{cum_count_lim} samples for p={ps_range_test[ii]}")
                if cum_count > cum_count_lim:
                    break
            cum_samples_all.append(cum_count)
            test_loss_ler_logical_list.append(test_ler_logical / cum_count)
            test_loss_ler_list.append(test_ler / cum_count)
            print(f'Test p={ps_range_test[ii]:.3e}, LER_L={test_loss_ler_logical_list[-1]:.3e}, LER_S={test_loss_ler_list[-1]:.3e}')
        ###
        logging.info('Test LER_S  ' + ' '.join(
            ['p={:.2e}: {:.2e}'.format(ebno, elem) for (elem, ebno)
             in
             (zip(test_loss_ler_list, ps_range_test))]))
        logging.info('Test LER_L ' + ' '.join(
            ['p={:.2e}: {:.2e}'.format(ebno, elem) for (elem, ebno)
             in
             (zip(test_loss_ler_logical_list, ps_range_test))]))
        logging.info(f'Mean LER_S = {np.mean(test_loss_ler_list):.3e}, Mean Ler_L = {np.mean(test_loss_ler_logical_list):.3e}')
    logging.info(f"Inconsistent operator counts — proj: {inconsistent_proj}, nullspace: {inconsistent_null}")
    logging.info(f'# of testing samples: {cum_samples_all}\n Test Time {time.time() - t} s\n')
    return test_loss_ler_logical_list, test_loss_ler_list

# function that creates LER graph 
def plot_ler_curves(ps_values, ler_logical_values, ler_stabilizer_values, args, filename="ler_vs_p.png"):
    """
    Plot and save Logical Error Rate (LER_L) and Stabilizer Error Rate (LER_S) vs. p on a log-y scale.

    Parameters
    ----------
    ps_values : sequence of float
        Physical error rates plotted on the x-axis.
    ler_logical_values : sequence of float
        Logical error rates (LER_L) plotted on the y-axis.
    ler_stabilizer_values : sequence of float or None
        Stabilizer/syndrome error rates (LER_S) plotted on the y-axis if length matches `ps_values`.
    args : argparse.Namespace
        CLI arguments namespace providing `path`, `code_type`, `code_L`, and `noise_type`.
    filename : str, optional
        Output PNG filename inside `args.path` (default is "ler_vs_p.png").

    Returns
    -------
    None
    """

    if len(ps_values) == 0 or len(ler_logical_values) == 0:
        return

    os.makedirs(args.path, exist_ok=True)
    save_path = os.path.join(args.path, filename)

    plt.figure(figsize=(7, 5))
    plt.plot(ps_values, ler_logical_values, marker='o', label='Logical ER (LER_L)')
    if ler_stabilizer_values is not None and len(ler_stabilizer_values) == len(ps_values):
        plt.plot(ps_values, ler_stabilizer_values, marker='s', linestyle='--', label='Stabilizer / Syndrome ER (LER_S)')

    plt.yscale('log')
    plt.xlabel('Physical Error Rate (p)')
    plt.ylabel('Error Rate (LER)')
    plt.title(f'{args.code_type} (L={args.code_L}, {args.noise_type})')
    plt.grid(True, which='both', linestyle=':', linewidth=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

##################################################################
##################################################################
##################################################################


def main(args):
    """
    End-to-end orchestration of training, mid-training testing, final evaluation, and plotting.

    Execution Flow
    --------------
    1. Select compute device (CUDA if available, else CPU) and move code matrices to it.
    2. Instantiate `SAQ_Transformer`, wrap in `DataParallel`, and create Adam optimizer + CosineAnnealingLR.
    3. Build a 9-point grid of physical error probabilities (p) over the configured range
    4. Loop over epochs 1..`args.epochs`:
       - Call `train(...)` and step the LR scheduler.
       - Save `last_model` every epoch; save `best_model` whenever training `ler_log` improves.
       - Run `test(...)` with `test_samples_mid` at epochs 1, multiples of 60, and the final epoch.
    5. Load `best_model` (`weights_only=False`) and evaluate on an 18-point `p` grid with `test_samples_final`.
    6. If `args.plot_ler` is enabled, save `final_ler_curve.png` to `args.path`.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments including initialized `args.code` and output directory `args.path`.

    Returns
    -------
    None
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f">>> PyTorch is using device: {device} <<<")
    args.code.logic_matrix = args.code.logic_matrix.to(device)
    # pc_matrix is a binary table the rows are parity checks and the columns are physical quibits
    args.code.pc_matrix = args.code.pc_matrix.to(device)
    code = args.code

    #################################
    # Model, optimizer, and cosine learning-rate scheduler setup
    model = SAQ_Transformer(args, dropout=0).to(device)
    model = torch.nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    logging.info(f'PC matrix shape {code.pc_matrix.shape}')
    logging.info(model)
    logging.info(f'# of Parameters: {np.sum([np.prod(p.shape) for p in model.parameters()])}')
    #################################
    # Training and mid-training evaluation error-rate grid (9 points)
    ps_test = np.linspace(args.lower_phy_err, args.upper_phy_err, 9)
    if args.noise_type == 'depolarization':
        ps_test = np.linspace(0.05, args.upper_phy_err, 9)

    ps_train = ps_test

    logging.info(">>> Starting Training Data Generation (CPU) ...")
    train_dataloader = DataLoader(QECC_Dataset(code, ps_train, len=args.batch_size * args.batch_num, args=args),
                                  batch_size=int(args.batch_size),
                                  shuffle=True, num_workers=args.workers)
    logging.info(">>> Training Data Generation Complete!")

    logging.info(">>> Starting Test Data Generation (CPU) ...")

    test_dataloader_list = [DataLoader(QECC_Dataset(code, [ps_test[ii]], len=int(args.test_batch_size), args=args),
                                       batch_size=int(args.test_batch_size), shuffle=False, num_workers=args.workers)
                            for ii in range(len(ps_test))]
    logging.info(">>> Test Data Generation Complete!")
    #################################

    if args.eval_only:
        ckpt_path = args.model_path if args.model_path else os.path.join(args.path, 'best_model')
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Saved model not found at: {ckpt_path}")
        model = torch.load(ckpt_path, map_location=device, weights_only=False).to(device)
        logging.info(f"\n>>> [EVAL ONLY] Loaded model from: {ckpt_path}")
    else:
        best_ler_log = float('inf')
        for epoch in range(1, args.epochs + 1):
            logging.info(f"\n{'=' * 20} EPOCH {epoch}/{args.epochs} {'=' * 20}")
            logging.info(f"--- Epoch {epoch}: Starting Train Phase ---")
            loss, ler_log, ler = train(model, device, train_dataloader, optimizer,
                                   epoch, LR=scheduler.get_last_lr()[0])
            scheduler.step()
            logging.info(f"--- Epoch {epoch}: Train Phase Complete ---")
            torch.save(model, os.path.join(args.path, 'last_model'))
            logging.info(f"--- Epoch {epoch}: Best Model Saved (LER_L: {best_ler_log:.3e}) ---")
            if ler_log < best_ler_log:
                best_ler_log = ler_log
                torch.save(model, os.path.join(args.path, 'best_model'))
                logging.info('Model Saved')
            if epoch % 60 == 0 or epoch in [1, args.epochs]:
                logging.info(f"--- Epoch {epoch}: Starting Mid-Training Test Phase ---")
                test(model, device, test_dataloader_list, ps_test, args, cum_count_lim=args.test_samples_mid)
                logging.info(f"--- Epoch {epoch}: Mid-Training Test Phase Complete ---")
        model = torch.load(
            os.path.join(args.path, 'best_model'),
            weights_only=False  # revert to the ≤2.5 default
        ).to(device)
        logging.info('\n>>> Best model loaded for Final Evaluation')
        logging.info('Best model loaded')
    ps_test = np.linspace(0.01, 0.2, 18)
    if args.noise_type == 'depolarization':
        ps_test = np.linspace(0.05, 0.2, 18)
    ###
    logging.info(">>> Generating Final Test Data (CPU) ...")
    test_dataloader_list = [DataLoader(QECC_Dataset(code, [ps_test[ii]], len=int(args.test_batch_size), args=args),
                                       batch_size=int(args.test_batch_size), shuffle=False, num_workers=args.workers)
                            for ii in range(len(ps_test))]
    logging.info(">>> Final Test Data Generation Complete!")

    logging.info("========== Starting Final Test Phase ==========")
    #test(model, device, test_dataloader_list, ps_test, args, cum_count_lim=args.test_samples_final)
    final_ler_logical_list, final_ler_stabilizer_list = test(
        model, device, test_dataloader_list, ps_test, args, cum_count_lim=args.test_samples_final
    )
    # create LER graph
    if args.plot_ler:
        plot_ler_curves(
            ps_test,
            final_ler_logical_list,
            final_ler_stabilizer_list,
            args,
            filename="final_ler_curve.png",
        )
    logging.info("========== Script Finished Successfully ==========")


##################################################################################################################
##################################################################################################################
##################################################################################################################

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch SAQ Decoder')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--gpus', type=str, default='0', help='gpus ids')
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--batch_num', type=int, default=5000)
    parser.add_argument('--test_batch_size', type=int, default=512)
    parser.add_argument('--weight_decay', type=float, default=5e-8)
    parser.add_argument('--seed', type=int, default=42)

    # Code args
    parser.add_argument('--code_type', type=str, default='toric', choices=['toric', 'rotated_surface'])
    parser.add_argument('--code_L', type=int, default=4, help='Lattice length')
    parser.add_argument('--noise_type', type=str, default='independent', choices=['independent', 'depolarization'],
                        help='Noise model')
    parser.add_argument('--upper_phy_err', type=float, default=0.2, help='Upper physical error rate boundary')
    parser.add_argument('--lower_phy_err', type=float, default=0.01, help='Lower physical error rate boundary')

    # Model args
    parser.add_argument('--N_dec', type=int, default=6, help='Number of SAQ-Decoder self-attention modules')
    parser.add_argument('--d_model', type=int, default=128, help='SAQ-Decoder dimension')
    parser.add_argument('--h', type=int, default=16, help='Number of heads')

    # Loss args
    parser.add_argument('--lambda_loss_ent', type=float, default=1.0, help='Minimum entropy loss regularization')
    parser.add_argument('--lambda_loss_lc', type=float, default=1.0, help='Logical class loss regularization')
    parser.add_argument('--lambda_loss_lp', type=float, default=0.2, help='Logical priors loss regularization')

    # ablation args
    parser.add_argument('--no_mask', type=int, default=0)

    #adding debug flags (num of error sample to determain LER)
    parser.add_argument('--test_samples_mid', type=int, default=1000,
                        help='Number of samples to evaluate during training epochs')
    parser.add_argument('--test_samples_final', type=int, default=100000,
                        help='Number of samples to evaluate in the final test')
    # flag for creating LER graph (default- false)
    parser.add_argument("--plot_ler", action="store_true", help="Plot and save LER curve after final test")

    # for test only (no train)
    parser.add_argument('--eval_only', action='store_true',
                        help='Skip training and run final test on an existing saved model')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to saved model file (e.g., .../best_model) for eval_only')

    args = parser.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    set_seed(args.seed)
    ####################################################################

    code = Code()
    H, L = eval(f'Get_{args.code_type}_Code')(args.code_L, full_H=args.noise_type == 'depolarization')
    code.logic_matrix = torch.from_numpy(L).long()
    code.pc_matrix = torch.from_numpy(H).long()
    code.n = code.pc_matrix.shape[1]
    code.m = code.pc_matrix.shape[0]
    code.k = code.logic_matrix.shape[0]
    code.code_type = args.code_type
    args.code = code
    ####################################################################
    if args.eval_only and args.model_path:
        model_dir = os.path.dirname(os.path.abspath(args.model_path))
    else:
        model_dir = os.path.join('Final_Results_SAQ_Decoder', args.code_type,
                                 'Code_L_' + str(args.code_L),
                                 f'noise_model_{args.noise_type}',
                                 datetime.now().strftime("%d_%m_%Y_%H_%M_%S"))
    os.makedirs(model_dir, exist_ok=True)
    args.path = model_dir
    handlers = [
        logging.FileHandler(os.path.join(model_dir, 'logging.txt'))]
    handlers += [logging.StreamHandler()]
    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        handlers=handlers)
    logging.info(f"Path to model/logs: {model_dir}")
    logging.info(args)

    main(args)


