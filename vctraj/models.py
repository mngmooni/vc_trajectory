"""Censoring-aware event-sequence CVAE.

Path likelihood for one snapshot (events e_1..e_n inside the observation window):
    sum_k [ log f(gap_k) + log p(type_k | gap_k) + [amount known] log p(amount_k | type_k)
            + [type_k = ACQ] log p(disclosed_k) ]
  + [no terminal event] log S(time left until the window ends)
f is a log-normal mixture over the gap in months, S = 1 - CDF. With use_latent=False the
same decoder runs with z fixed to 0 (an autoregressive model without a latent variable).

Prior: N(0, I), or with conditional_prior=True a learned p(z | condition) as in the standard
CVAE (Sohn et al., 2015), so z can carry company-specific information at prediction time.
Decoder input dropout (Bowman et al., 2016) hides some previous events from the decoder while
training, so the decoder has to rely on z for what the history no longer tells it.
"""
import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import EVENT_TOKENS, TOKEN_TO_INDEX, CVAEConfig

NUMBER_OF_TOKENS = len(EVENT_TOKENS)
START_TOKEN_INDEX = NUMBER_OF_TOKENS
LOG_SCALE_MIN, LOG_SCALE_MAX = -4.0, 3.0
IPO_INDEX, ACQUISITION_INDEX, CLOSE_INDEX = TOKEN_TO_INDEX["IPO"], TOKEN_TO_INDEX["ACQ"], TOKEN_TO_INDEX["CLOSE"]
TERMINAL_INDICES = torch.tensor([IPO_INDEX, ACQUISITION_INDEX, CLOSE_INDEX])


def split_mixture_parameters(raw: torch.Tensor, number_of_components: int):
    logits, means, log_scales = raw.split(number_of_components, dim=-1)
    return F.log_softmax(logits, dim=-1), means, log_scales.clamp(LOG_SCALE_MIN, LOG_SCALE_MAX)


def normal_mixture_log_density(value, log_weights, means, log_scales):
    """log p(value) under a mixture of normals; value has the same leading shape without the last dim."""
    standardized = (value.unsqueeze(-1) - means) / log_scales.exp()
    component_log_density = -0.5 * standardized ** 2 - log_scales - 0.5 * math.log(2 * math.pi)
    return torch.logsumexp(log_weights + component_log_density, dim=-1)


def normal_mixture_log_survival(value, log_weights, means, log_scales):
    """log P(X > value) under a mixture of normals, computed stably with log_ndtr."""
    standardized = (value.unsqueeze(-1) - means) / log_scales.exp()
    return torch.logsumexp(log_weights + torch.special.log_ndtr(-standardized), dim=-1)


def sample_normal_mixture(log_weights, means, log_scales):
    component = torch.distributions.Categorical(logits=log_weights).sample()
    chosen_mean = means.gather(-1, component.unsqueeze(-1)).squeeze(-1)
    chosen_log_scale = log_scales.gather(-1, component.unsqueeze(-1)).squeeze(-1)
    return chosen_mean + chosen_log_scale.exp() * torch.randn_like(chosen_mean)


class TrajectoryCVAE(nn.Module):
    def __init__(self, condition_dim: int, config: CVAEConfig):
        super().__init__()
        self.config = config
        hidden, embedding, latent = config.hidden_dim, config.event_embedding_dim, config.latent_dim
        components = config.number_of_mixture_components
        self.condition_encoder = nn.Sequential(nn.Linear(condition_dim, hidden), nn.ReLU(),
                                               nn.Linear(hidden, hidden), nn.ReLU())
        self.type_embedding = nn.Embedding(NUMBER_OF_TOKENS + 1, embedding)
        # continuous parts of an event: log gap, standardized amount, amount known, disclosed
        self.event_projection = nn.Sequential(nn.Linear(embedding + 4, embedding), nn.ReLU())

        self.posterior_gru = nn.GRU(embedding, hidden, batch_first=True)
        self.posterior_head = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 2 * latent))

        if config.conditional_prior:
            self.prior_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2 * latent))

        self.decoder_initial = nn.Linear(hidden + latent, hidden)
        self.decoder_gru = nn.GRU(embedding + hidden, hidden, batch_first=True)
        self.gap_head = nn.Linear(hidden, 3 * components)
        self.type_head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, NUMBER_OF_TOKENS))
        self.amount_head = nn.Sequential(nn.Linear(hidden + embedding, hidden), nn.ReLU(), nn.Linear(hidden, 3 * components))
        self.disclosure_head = nn.Linear(hidden, 1)

    # ----- building blocks -------------------------------------------------------------
    def embed_events(self, event_types, gap_months, standardized_amount, amount_mask, disclosed):
        continuous = torch.stack([torch.log(gap_months), standardized_amount * amount_mask, amount_mask, disclosed], dim=-1)
        return self.event_projection(torch.cat([self.type_embedding(event_types), continuous], dim=-1))

    def start_embedding(self, batch_size: int, device) -> torch.Tensor:
        start_types = torch.full((batch_size,), START_TOKEN_INDEX, dtype=torch.long, device=device)
        ones = torch.ones(batch_size, device=device)
        zeros = torch.zeros(batch_size, device=device)
        return self.embed_events(start_types, ones, zeros, zeros, zeros)

    def sequence_with_start(self, batch) -> torch.Tensor:
        """[start, e_1, ..., e_L] embeddings, shape (batch, L+1, embedding)."""
        events = self.embed_events(batch["event_types"], batch["gap_months"], batch["standardized_amount"],
                                   batch["amount_mask"], batch["disclosed"])
        start = self.start_embedding(events.shape[0], events.device).unsqueeze(1)
        return torch.cat([start, events], dim=1)

    def encode_posterior(self, condition_hidden, sequence_embeddings, batch):
        outputs, _ = self.posterior_gru(sequence_embeddings)
        last_index = batch["number_of_events"].view(-1, 1, 1).expand(-1, 1, outputs.shape[-1])
        summary = outputs.gather(1, last_index).squeeze(1)
        censor_features = torch.stack([torch.log1p(batch["censor_remaining_months"]), batch["ends_with_terminal"]], dim=-1)
        mean, log_variance = self.posterior_head(torch.cat([condition_hidden, summary, censor_features], dim=-1)).chunk(2, dim=-1)
        return mean, log_variance.clamp(-8.0, 8.0)

    def prior_parameters(self, condition_hidden):
        """Mean and log-variance of p(z | condition); zeros for the N(0, I) prior."""
        if self.config.conditional_prior:
            mean, log_variance = self.prior_head(condition_hidden).chunk(2, dim=-1)
            return mean, log_variance.clamp(-8.0, 8.0)
        zeros = torch.zeros(condition_hidden.shape[0], self.config.latent_dim, device=condition_hidden.device)
        return zeros, zeros

    def sample_prior(self, condition_hidden):
        if not self.config.use_latent:
            return torch.zeros(condition_hidden.shape[0], self.config.latent_dim, device=condition_hidden.device)
        return self.sample_latent(*self.prior_parameters(condition_hidden))

    def drop_decoder_inputs(self, sequence_embeddings):
        """While training, replace each previous-event input (not the start token) by zeros with
        probability decoder_input_dropout."""
        rate = self.config.decoder_input_dropout
        if not (self.training and rate > 0):
            return sequence_embeddings
        keep = (torch.rand(sequence_embeddings.shape[:2], device=sequence_embeddings.device) >= rate).float()
        keep[:, 0] = 1.0
        return sequence_embeddings * keep.unsqueeze(-1)

    def initial_decoder_state(self, condition_hidden, latent):
        return torch.tanh(self.decoder_initial(torch.cat([condition_hidden, latent], dim=-1))).unsqueeze(0)

    def decoder_run(self, sequence_embeddings, condition_hidden, hidden_state):
        repeated_condition = condition_hidden.unsqueeze(1).expand(-1, sequence_embeddings.shape[1], -1)
        return self.decoder_gru(torch.cat([sequence_embeddings, repeated_condition], dim=-1), hidden_state)

    def gap_parameters(self, decoder_output):
        return split_mixture_parameters(self.gap_head(decoder_output), self.config.number_of_mixture_components)

    def type_log_probabilities(self, decoder_output, gap_months):
        return F.log_softmax(self.type_head(torch.cat([decoder_output, torch.log(gap_months).unsqueeze(-1)], dim=-1)), dim=-1)

    def amount_parameters(self, decoder_output, event_types):
        raw = self.amount_head(torch.cat([decoder_output, self.type_embedding(event_types)], dim=-1))
        return split_mixture_parameters(raw, self.config.number_of_mixture_components)

    def sample_latent(self, mean, log_variance):
        return mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)

    # ----- likelihood ------------------------------------------------------------------
    def path_log_likelihood(self, decoder_outputs, batch) -> Dict[str, torch.Tensor]:
        """decoder_outputs: (batch, L+1, hidden); output k predicts event k+1, output n predicts what follows e_n."""
        max_events = batch["event_types"].shape[1]
        event_outputs = decoder_outputs[:, :max_events]
        event_mask = batch["event_mask"]
        gap = batch["gap_months"]

        gap_log_weights, gap_means, gap_log_scales = self.gap_parameters(event_outputs)
        gap_term = (normal_mixture_log_density(torch.log(gap), gap_log_weights, gap_means, gap_log_scales)
                    - torch.log(gap)) * event_mask

        type_log_probs = self.type_log_probabilities(event_outputs, gap)
        type_term = type_log_probs.gather(-1, batch["event_types"].unsqueeze(-1)).squeeze(-1) * event_mask

        amount_log_weights, amount_means, amount_log_scales = self.amount_parameters(event_outputs, batch["event_types"])
        amount_term = normal_mixture_log_density(batch["standardized_amount"], amount_log_weights, amount_means,
                                                 amount_log_scales) * batch["amount_mask"]

        disclosure_logit = self.disclosure_head(event_outputs).squeeze(-1)
        disclosure_term = -F.binary_cross_entropy_with_logits(disclosure_logit, batch["disclosed"],
                                                              reduction="none") * batch["disclosure_mask"]

        # censoring: nothing happened during the time left after the last event
        after_last = decoder_outputs.gather(
            1, batch["number_of_events"].view(-1, 1, 1).expand(-1, 1, decoder_outputs.shape[-1])).squeeze(1)
        censor_log_weights, censor_means, censor_log_scales = self.gap_parameters(after_last)
        time_left = batch["censor_remaining_months"].clamp(min=1e-3)
        log_survival = normal_mixture_log_survival(torch.log(time_left), censor_log_weights, censor_means, censor_log_scales)
        has_censoring = (batch["ends_with_terminal"] == 0) & (batch["censor_remaining_months"] > 0)
        censor_term = torch.where(has_censoring, log_survival, torch.zeros_like(log_survival))

        return dict(gap=gap_term.sum(-1), type=type_term.sum(-1), amount=amount_term.sum(-1),
                    disclosure=disclosure_term.sum(-1), censor=censor_term)

    def reconstruction_terms(self, batch, condition_hidden, sequence_embeddings, latent) -> Dict[str, torch.Tensor]:
        decoder_outputs, _ = self.decoder_run(sequence_embeddings, condition_hidden,
                                              self.initial_decoder_state(condition_hidden, latent))
        return self.path_log_likelihood(decoder_outputs, batch)

    @torch.no_grad()
    def importance_weighted_log_likelihood(self, batch, number_of_samples: int = 50) -> torch.Tensor:
        """log p(path | condition) per sequence. Exact for the model without z; for the CVAE an
        importance-sampling estimate with the posterior as proposal (tighter than the ELBO), so the
        two models can be compared on the same footing."""
        condition_hidden = self.condition_encoder(batch["condition"])
        sequence_embeddings = self.sequence_with_start(batch)
        if not self.config.use_latent:
            latent = torch.zeros(condition_hidden.shape[0], self.config.latent_dim, device=condition_hidden.device)
            return sum(self.reconstruction_terms(batch, condition_hidden, sequence_embeddings, latent).values())
        mean, log_variance = self.encode_posterior(condition_hidden, sequence_embeddings, batch)
        posterior = torch.distributions.Normal(mean, torch.exp(0.5 * log_variance))
        prior_mean, prior_log_variance = self.prior_parameters(condition_hidden)
        prior = torch.distributions.Normal(prior_mean, torch.exp(0.5 * prior_log_variance))
        log_weights = []
        for _ in range(number_of_samples):
            latent = posterior.sample()
            reconstruction = sum(self.reconstruction_terms(batch, condition_hidden, sequence_embeddings, latent).values())
            log_weights.append(reconstruction + prior.log_prob(latent).sum(-1) - posterior.log_prob(latent).sum(-1))
        return torch.logsumexp(torch.stack(log_weights), dim=0) - math.log(number_of_samples)

    def forward(self, batch, kl_weight: float = 1.0, free_bits_per_dim: float = 0.0):
        condition_hidden = self.condition_encoder(batch["condition"])
        sequence_embeddings = self.sequence_with_start(batch)
        if self.config.use_latent:
            mean, log_variance = self.encode_posterior(condition_hidden, sequence_embeddings, batch)
            latent = self.sample_latent(mean, log_variance)
            prior_mean, prior_log_variance = self.prior_parameters(condition_hidden)
            # KL( q(z | path, condition) || p(z | condition) ) per dimension, (batch, latent)
            kl_per_dim = 0.5 * (prior_log_variance - log_variance
                                + (log_variance.exp() + (mean - prior_mean) ** 2) / prior_log_variance.exp() - 1.0)
            kl_for_report = kl_per_dim.sum(-1).mean()
            kl_for_loss = torch.clamp(kl_per_dim.mean(0), min=free_bits_per_dim).sum() if free_bits_per_dim > 0 else kl_for_report
        else:
            latent = torch.zeros(condition_hidden.shape[0], self.config.latent_dim, device=condition_hidden.device)
            kl_for_report = kl_for_loss = torch.zeros((), device=condition_hidden.device)

        # the posterior saw the full path; the decoder may see it with some inputs dropped
        terms = self.reconstruction_terms(batch, condition_hidden, self.drop_decoder_inputs(sequence_embeddings), latent)
        reconstruction = sum(terms.values())                                              # (batch,)
        loss = -reconstruction.mean() + kl_weight * kl_for_loss
        report = {name: value.mean().item() for name, value in terms.items()}
        report.update(reconstruction=reconstruction.mean().item(), kl=kl_for_report.item(),
                      negative_elbo=(-reconstruction.mean() + kl_for_report).item())
        return loss, report
