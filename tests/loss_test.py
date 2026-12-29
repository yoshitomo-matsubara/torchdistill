import copy
import functools
import json
import math
import os
from unittest import TestCase

import torch
import torchvision.models as tv_models
import torchvision.transforms as transforms
import yaml
from PIL import Image

import torchdistill.losses.high_level  # noqa: registers high-level losses
import torchdistill.losses.mid_level  # noqa: registers mid-level losses
import torchdistill.models.wrapper  # noqa: registers auxiliary model wrappers
from torchdistill.core.forward_hook import ForwardHookManager
from torchdistill.core.util import update_io_dict
from torchdistill.losses.mid_level import OffPolicyKDLoss, OnPolicyKDLoss
from torchdistill.losses.registry import get_high_level_loss, get_mid_level_loss
from torchdistill.models.wrapper import AuxiliaryModelWrapper

DEVICE = torch.device('cpu')
DEVICE_IDS = [0]
DISTRIBUTED = False
IMAGE_PATHS = [
    'tests/fixtures/imgs/random_400x600.jpg',
    'tests/fixtures/imgs/random_512x512.jpg',
    'tests/fixtures/imgs/random_600x400.jpg',
    'tests/fixtures/imgs/random_600x600.jpg',
]
CONFIG_ROOT = 'configs/sample/ilsvrc2012'
OUTPUT_PATH = 'tests/fixtures/losses/pre-computed_loss.json'


def load_yaml_raw(yaml_path):
    """Load a YAML file without executing custom constructors."""
    class RawLoader(yaml.SafeLoader):
        pass

    def handle_join(loader, node):
        seq = loader.construct_sequence(node, deep=True)
        return ''.join(str(s) for s in seq)

    def handle_unknown(loader, tag_suffix, node):
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        elif isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    RawLoader.add_constructor('!join', handle_join)
    RawLoader.add_multi_constructor('!', handle_unknown)

    with open(yaml_path) as f:
        return yaml.load(f, Loader=RawLoader)


def get_transform():
    """Deterministic eval-style transform: no random crop or flip."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@functools.lru_cache(maxsize=1)
def create_student():
    return tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1).eval()


@functools.lru_cache(maxsize=1)
def create_teacher():
    return tv_models.resnet34(weights=tv_models.ResNet34_Weights.IMAGENET1K_V1).eval()


def create_aux_wrapper(wrapper_key, wrapper_kwargs, teacher_model=None, student_model=None):
    from torchdistill.models.registry import get_auxiliary_model_wrapper
    kwargs = copy.deepcopy(wrapper_kwargs)
    kwargs['device'] = DEVICE
    kwargs['device_ids'] = DEVICE_IDS
    kwargs['distributed'] = DISTRIBUTED
    if teacher_model is not None:
        kwargs['teacher_model'] = teacher_model
    if student_model is not None:
        kwargs['student_model'] = student_model
    return get_auxiliary_model_wrapper(wrapper_key, **kwargs).eval()


def setup_hooks(model, hook_config, hook_manager):
    for path in hook_config.get('output', []):
        hook_manager.add_hook(model, path, requires_input=False, requires_output=True)
    for path in hook_config.get('input', []):
        hook_manager.add_hook(model, path, requires_input=True, requires_output=False)


def run_forward(model, x, hook_manager):
    """Run forward and secondary_forward (for AuxiliaryModelWrapper), return extracted io_dict."""
    with torch.no_grad():
        output = model(x)
    extracted = hook_manager.pop_io_dict()
    extracted['.'] = {'output': output}
    if isinstance(model, AuxiliaryModelWrapper):
        with torch.no_grad():
            model.secondary_forward(extracted)
        update_io_dict(extracted, hook_manager.pop_io_dict())
    return output, extracted


def run_config(yaml_path, student, teacher, image_tensor, targets, train_key=None):
    """Parse YAML, build hooks and criterion from config, return scalar loss value."""
    config = load_yaml_raw(yaml_path)
    train_config = config['train'][train_key] if train_key else config['train']

    teacher_config = train_config['teacher']
    student_config = train_config['student']
    criterion_config = train_config['criterion']

    teacher_hook_config = teacher_config.get('forward_hook') or {'input': [], 'output': []}
    student_hook_config = student_config.get('forward_hook') or {'input': [], 'output': []}

    teacher_aux = teacher_config.get('auxiliary_model_wrapper') or {}
    student_aux = student_config.get('auxiliary_model_wrapper') or {}
    teacher_wrapper_key = teacher_aux.get('key') if teacher_aux else None
    student_wrapper_key = student_aux.get('key') if student_aux else None
    teacher_wrapper_kwargs = copy.deepcopy(teacher_aux.get('kwargs') or {}) if teacher_aux else {}
    student_wrapper_kwargs = copy.deepcopy(student_aux.get('kwargs') or {}) if student_aux else {}

    teacher_model = create_aux_wrapper(teacher_wrapper_key, teacher_wrapper_kwargs, teacher_model=copy.deepcopy(teacher)) \
        if teacher_wrapper_key else copy.deepcopy(teacher)
    student_model = create_aux_wrapper(student_wrapper_key, student_wrapper_kwargs, student_model=copy.deepcopy(student)) \
        if student_wrapper_key else copy.deepcopy(student)

    teacher_hook_mgr = ForwardHookManager(DEVICE)
    student_hook_mgr = ForwardHookManager(DEVICE)
    setup_hooks(teacher_model, teacher_hook_config, teacher_hook_mgr)
    setup_hooks(student_model, student_hook_config, student_hook_mgr)

    _, teacher_io_dict = run_forward(teacher_model, image_tensor, teacher_hook_mgr)
    _, student_io_dict = run_forward(student_model, image_tensor, student_hook_mgr)

    criterion = get_high_level_loss(criterion_config)
    io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
    with torch.no_grad():
        loss = criterion(io_dict, {}, targets)
    return loss.item()


def run_config_subterm(yaml_path, sub_term_key, student, teacher, image_tensor):
    """Parse YAML, build hooks and a single WeightedSumLoss sub-term's mid-level criterion,
    return scalar loss value."""
    config = load_yaml_raw(yaml_path)
    train_config = config['train']

    teacher_config = train_config['teacher']
    student_config = train_config['student']
    sub_term_criterion_config = train_config['criterion']['kwargs']['sub_terms'][sub_term_key]['criterion']

    teacher_hook_config = teacher_config.get('forward_hook') or {'input': [], 'output': []}
    student_hook_config = student_config.get('forward_hook') or {'input': [], 'output': []}

    teacher_model = copy.deepcopy(teacher)
    student_model = copy.deepcopy(student)

    teacher_hook_mgr = ForwardHookManager(DEVICE)
    student_hook_mgr = ForwardHookManager(DEVICE)
    setup_hooks(teacher_model, teacher_hook_config, teacher_hook_mgr)
    setup_hooks(student_model, student_hook_config, student_hook_mgr)

    _, teacher_io_dict = run_forward(teacher_model, image_tensor, teacher_hook_mgr)
    _, student_io_dict = run_forward(student_model, image_tensor, student_hook_mgr)

    criterion = get_mid_level_loss(sub_term_criterion_config)
    with torch.no_grad():
        loss = criterion(student_io_dict, teacher_io_dict)
    return loss.item()


class MidLevelLossTest(TestCase):
    @classmethod
    def setUpClass(cls):
        # single-threaded CPU ops for deterministic floating-point results
        torch.set_num_threads(1)
        transform = get_transform()
        tensors = [transform(Image.open(p).convert('RGB')) for p in IMAGE_PATHS]
        cls.image_tensor = torch.stack(tensors)          # (4, 3, 224, 224)
        cls.targets = torch.zeros(4, dtype=torch.long)
        # SSKDLoss requires targets of size batch_size // 4 (one per original image)
        cls.sskd_target = torch.zeros(1, dtype=torch.long)
        cls.student = create_student()
        cls.teacher = create_teacher()
        cls.results = {}
        try:
            with open(OUTPUT_PATH) as f:
                cls.expected_losses = json.load(f)
        except FileNotFoundError:
            cls.expected_losses = {}

    @classmethod
    def tearDownClass(cls):
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        with open(OUTPUT_PATH, 'w') as f:
            json.dump(cls.results, f, indent=2)

    def setUp(self):
        # reproducible random init of auxiliary wrapper parameters
        torch.manual_seed(0)

    def _record(self, key, value):
        self.results[key] = value

    def _assert_loss_close(self, key, computed, rel_tol=1e-5, abs_tol=1e-6):
        expected = self.expected_losses.get(key)
        if expected is None:
            return
        if math.isnan(expected):
            self.assertTrue(math.isnan(computed), f'{key}: expected NaN but got {computed}')
        else:
            self.assertTrue(
                math.isclose(computed, expected, rel_tol=rel_tol, abs_tol=abs_tol),
                f'{key}: computed {computed}, expected {expected}',
            )

    def test_at(self):
        key = 'at/resnet18_from_resnet34'
        loss = run_config(
            f'{CONFIG_ROOT}/at/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_cckd(self):
        key = 'cckd/resnet18_from_resnet50'
        yaml_path = f'{CONFIG_ROOT}/cckd/resnet18_from_resnet50.yaml'
        config = load_yaml_raw(yaml_path)
        train_config = config['train']
        teacher_config = train_config['teacher']
        student_config = train_config['student']
        criterion_config = copy.deepcopy(train_config['criterion'])

        # Adapt teacher Linear4CCKD for ResNet-34 (512 features instead of ResNet-50's 2048)
        teacher_wrapper_kwargs = copy.deepcopy(teacher_config['auxiliary_model_wrapper']['kwargs'])
        teacher_wrapper_kwargs['linear_kwargs']['in_features'] = 512

        # Fix criterion: YAML uses 'kernel_params'/'key' but code needs 'kernel_config'/'type'
        cckd_kwargs = criterion_config['kwargs']['sub_terms']['cckd']['criterion']['kwargs']
        cckd_kwargs['kernel_config'] = cckd_kwargs.pop('kernel_params')
        cckd_kwargs['kernel_config']['type'] = cckd_kwargs['kernel_config'].pop('key')

        teacher_model = create_aux_wrapper(
            'Linear4CCKD', teacher_wrapper_kwargs, teacher_model=copy.deepcopy(self.teacher)
        )
        student_model = create_aux_wrapper(
            'Linear4CCKD',
            copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs']),
            student_model=copy.deepcopy(self.student),
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.targets)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())

    def test_cse_l2(self):
        key = 'cse_l2/resnet18_from_resnet34'
        loss = run_config(
            f'{CONFIG_ROOT}/cse_l2/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_dab(self):
        key = 'dab/resnet18_from_resnet50'
        yaml_path = f'{CONFIG_ROOT}/dab/resnet18_from_resnet50.yaml'
        config = load_yaml_raw(yaml_path)
        # Use stage1 which contains the AltActTransferLoss (DAB-specific loss)
        stage1_config = config['train']['stage1']
        teacher_config = stage1_config['teacher']
        student_config = stage1_config['student']
        criterion_config = stage1_config['criterion']

        # Adapt connectors: out_channels should match ResNet-34 teacher (64/128/256/512)
        # instead of ResNet-50 (256/512/1024/2048)
        teacher34_channels = {'connector1': 64, 'connector2': 128, 'connector3': 256, 'connector4': 512}
        student_wrapper_kwargs = copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs'])
        for cname, out_ch in teacher34_channels.items():
            conn = student_wrapper_kwargs['connectors'][cname]
            conn['conv2d_kwargs']['out_channels'] = out_ch
            if conn.get('bn2d_kwargs'):
                conn['bn2d_kwargs']['num_features'] = out_ch

        teacher_model = copy.deepcopy(self.teacher)
        student_model = create_aux_wrapper(
            'Connector4DAB', student_wrapper_kwargs, student_model=copy.deepcopy(self.student)
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.targets)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())

    def test_dist(self):
        key = 'dist/resnet18_from_resnet34'
        loss = run_config(
            f'{CONFIG_ROOT}/dist/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_dist_plus(self):
        key = 'dist_plus/resnet18_from_resnet34'
        loss = run_config(
            f'{CONFIG_ROOT}/dist_plus/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_fitnet_stage2(self):
        key = 'fitnet/resnet18_from_resnet152'
        loss = run_config(
            f'{CONFIG_ROOT}/fitnet/resnet18_from_resnet152.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
            train_key='stage2',
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_fsp(self):
        key = 'fsp/resnet18_from_resnet34'
        # Use stage1 which contains FSPLoss
        loss = run_config(
            f'{CONFIG_ROOT}/fsp/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
            train_key='stage1',
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_ft_stage2(self):
        key = 'ft/resnet18_from_resnet34'
        yaml_path = f'{CONFIG_ROOT}/ft/resnet18_from_resnet34.yaml'
        config = load_yaml_raw(yaml_path)
        stage2_config = config['train']['stage2']
        teacher_config = stage2_config['teacher']
        student_config = stage2_config['student']
        criterion_config = stage2_config['criterion']

        teacher_model = create_aux_wrapper(
            'Teacher4FactorTransfer',
            copy.deepcopy(teacher_config['auxiliary_model_wrapper']['kwargs']),
            teacher_model=copy.deepcopy(self.teacher),
        )
        student_model = create_aux_wrapper(
            'Student4FactorTransfer',
            copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs']),
            student_model=copy.deepcopy(self.student),
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.targets)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())

    def test_ickd(self):
        key = 'ickd/resnet18_from_resnet34'
        yaml_path = f'{CONFIG_ROOT}/ickd/resnet18_from_resnet34.yaml'
        config = load_yaml_raw(yaml_path)
        train_config = config['train']
        teacher_config = train_config['teacher']
        student_config = train_config['student']
        criterion_config = train_config['criterion']

        teacher_model = copy.deepcopy(self.teacher)
        student_model = create_aux_wrapper(
            'Student4ICKD',
            copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs']),
            student_model=copy.deepcopy(self.student),
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.targets)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())

    def test_kd_alexnet(self):
        key = 'kd/alexnet_from_resnet152'
        loss = run_config(
            f'{CONFIG_ROOT}/kd/alexnet_from_resnet152.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_kd_resnet18(self):
        key = 'kd/resnet18_from_resnet34'
        loss = run_config(
            f'{CONFIG_ROOT}/kd/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_kd_w_ls(self):
        key = 'kd_w_ls/resnet18_from_resnet34'
        loss = run_config(
            f'{CONFIG_ROOT}/kd_w_ls/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_kr(self):
        key = 'kr/resnet18_from_resnet34'
        yaml_path = f'{CONFIG_ROOT}/kr/resnet18_from_resnet34.yaml'
        config = load_yaml_raw(yaml_path)
        train_config = config['train']
        teacher_config = train_config['teacher']
        student_config = train_config['student']
        criterion_config = train_config['criterion']

        teacher_model = copy.deepcopy(self.teacher)
        student_model = create_aux_wrapper(
            'Student4KnowledgeReview',
            copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs']),
            student_model=copy.deepcopy(self.student),
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.targets)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())

    def test_pad_stage2(self):
        key = 'pad/resnet18_from_resnet34'
        yaml_path = f'{CONFIG_ROOT}/pad/resnet18_from_resnet34.yaml'
        config = load_yaml_raw(yaml_path)
        stage2_config = config['train']['stage2']
        teacher_config = stage2_config['teacher']
        student_config = stage2_config['student']
        criterion_config = stage2_config['criterion']

        teacher_model = copy.deepcopy(self.teacher)
        student_model = create_aux_wrapper(
            'VarianceBranch4PAD',
            copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs']),
            student_model=copy.deepcopy(self.student),
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.targets)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())

    def test_pkt(self):
        key = 'pkt/resnet18_from_resnet152'
        loss = run_config(
            f'{CONFIG_ROOT}/pkt/resnet18_from_resnet152.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        # PKTLoss's log-ratio KL-divergence over a small batch amplifies the tiny
        # cross-version floating-point drift in backbone activations, so it needs a looser tolerance.
        self._assert_loss_close(key, loss, rel_tol=1e-2)

    def test_rkd(self):
        key = 'rkd/resnet18_from_resnet34'
        loss = run_config(
            f'{CONFIG_ROOT}/rkd/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_skd_direction(self):
        key = 'skd_direction/resnet18_from_resnet34'
        loss = run_config_subterm(
            f'{CONFIG_ROOT}/skd/resnet18_from_resnet34.yaml', 'direction',
            self.student, self.teacher, self.image_tensor,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_skd_instance(self):
        key = 'skd_instance/resnet18_from_resnet34'
        loss = run_config_subterm(
            f'{CONFIG_ROOT}/skd/resnet18_from_resnet34.yaml', 'instance',
            self.student, self.teacher, self.image_tensor,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_spkd(self):
        key = 'spkd/resnet18_from_resnet34'
        loss = run_config(
            f'{CONFIG_ROOT}/spkd/resnet18_from_resnet34.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_srd(self):
        key = 'srd/resnet18_from_resnet34'
        yaml_path = f'{CONFIG_ROOT}/srd/resnet18_from_resnet34.yaml'
        config = load_yaml_raw(yaml_path)
        train_config = config['train']
        teacher_config = train_config['teacher']
        student_config = train_config['student']
        criterion_config = train_config['criterion']

        teacher_model = create_aux_wrapper(
            'SRDModelWrapper',
            copy.deepcopy(teacher_config['auxiliary_model_wrapper']['kwargs']),
            teacher_model=copy.deepcopy(self.teacher),
        )
        student_model = create_aux_wrapper(
            'SRDModelWrapper',
            copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs']),
            student_model=copy.deepcopy(self.student),
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.targets)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())

    def test_sskd_stage2(self):
        key = 'sskd/resnet18_from_resnet34'
        yaml_path = f'{CONFIG_ROOT}/sskd/resnet18_from_resnet34.yaml'
        config = load_yaml_raw(yaml_path)
        stage2_config = config['train']['stage2']
        teacher_config = stage2_config['teacher']
        student_config = stage2_config['student']
        criterion_config = stage2_config['criterion']

        teacher_model = create_aux_wrapper(
            'SSWrapper4SSKD',
            copy.deepcopy(teacher_config['auxiliary_model_wrapper']['kwargs']),
            teacher_model=copy.deepcopy(self.teacher),
        )
        student_model = create_aux_wrapper(
            'SSWrapper4SSKD',
            copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs']),
            student_model=copy.deepcopy(self.student),
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        # SSKDLoss expects batch_size % 4 == 0, structured as [orig, aug, aug, aug, ...].
        # The 4-image batch maps to 1 original (index 0) + 3 augmented (indices 1-3).
        # targets must have batch_size // 4 = 1 entry.
        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.sskd_target)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())

    def test_tfkd(self):
        key = 'tfkd/resnet18_from_resnet18'
        loss = run_config(
            f'{CONFIG_ROOT}/tfkd/resnet18_from_resnet18.yaml',
            self.student, self.teacher, self.image_tensor, self.targets,
        )
        self._record(key, loss)
        self._assert_loss_close(key, loss)

    def test_vid(self):
        key = 'vid/resnet18_from_resnet50'
        yaml_path = f'{CONFIG_ROOT}/vid/resnet18_from_resnet50.yaml'
        config = load_yaml_raw(yaml_path)
        train_config = config['train']
        teacher_config = train_config['teacher']
        student_config = train_config['student']
        criterion_config = train_config['criterion']

        student_wrapper_kwargs = copy.deepcopy(student_config['auxiliary_model_wrapper']['kwargs'])
        # Remap 'regressor_kwargs' -> 'kwargs' to match wrapper code expectation.
        # Adapt out_channels/middle_channels to match ResNet-34 teacher channels (64/128/256/512).
        teacher34_channels = {'regressor1': 64, 'regressor2': 128, 'regressor3': 256, 'regressor4': 512}
        for rname, out_ch in teacher34_channels.items():
            reg_config = student_wrapper_kwargs['regressors'][rname]
            rk = reg_config.pop('regressor_kwargs')
            rk['out_channels'] = out_ch
            rk['middle_channels'] = out_ch
            reg_config['kwargs'] = rk

        teacher_model = copy.deepcopy(self.teacher)
        student_model = create_aux_wrapper(
            'VariationalDistributor4VID', student_wrapper_kwargs, student_model=copy.deepcopy(self.student)
        )

        teacher_hook_mgr = ForwardHookManager(DEVICE)
        student_hook_mgr = ForwardHookManager(DEVICE)
        setup_hooks(teacher_model, teacher_config['forward_hook'], teacher_hook_mgr)
        setup_hooks(student_model, student_config['forward_hook'], student_hook_mgr)

        _, teacher_io_dict = run_forward(teacher_model, self.image_tensor, teacher_hook_mgr)
        _, student_io_dict = run_forward(student_model, self.image_tensor, student_hook_mgr)

        criterion = get_high_level_loss(criterion_config)
        io_dict = {'teacher': teacher_io_dict, 'student': student_io_dict}
        with torch.no_grad():
            loss = criterion(io_dict, {}, self.targets)
        self._record(key, loss.item())
        self._assert_loss_close(key, loss.item())


class AutoregressiveKDLossUnitTest(TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.batch_size, self.seq_len, self.vocab_size, self.prompt_length = 2, 7, 11, 3
        self.student_logits = torch.randn(self.batch_size, self.seq_len, self.vocab_size, generator=generator)
        self.teacher_logits = torch.randn(self.batch_size, self.seq_len, self.vocab_size, generator=generator)

    def _compute_loss(self, criterion, targets, student_logits=None, teacher_logits=None):
        student_logits = self.student_logits if student_logits is None else student_logits
        teacher_logits = self.teacher_logits if teacher_logits is None else teacher_logits
        return criterion({'.': {'output': student_logits}}, {'.': {'output': teacher_logits}}, targets)

    def _manual_kl(self, scored_pairs, kl_type):
        # Each scored pair is (batch index, index of the scored element), whose distribution is at index - 1
        kl_list = list()
        for batch_idx, elem_idx in scored_pairs:
            student_log_probs = torch.log_softmax(self.student_logits[batch_idx, elem_idx - 1], dim=-1)
            teacher_log_probs = torch.log_softmax(self.teacher_logits[batch_idx, elem_idx - 1], dim=-1)
            if kl_type == 'forward':
                kl_list.append((teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)).sum())
            else:
                kl_list.append((student_log_probs.exp() * (student_log_probs - teacher_log_probs)).sum())
        return torch.stack(kl_list).mean()

    def test_invalid_kl_type_raises(self):
        with self.assertRaises(ValueError):
            OffPolicyKDLoss(kl_type='symmetric')

    def test_invalid_normalization_raises(self):
        with self.assertRaisesRegex(ValueError, 'normalization'):
            OnPolicyKDLoss(normalization='batch')

    def test_normalization_with_unequal_response_lengths(self):
        labels = torch.full((2, 7), -100)
        labels[0, 3:6] = 1
        labels[1, 4] = 1
        aligned_labels = torch.full_like(labels, -100)
        aligned_labels[:, :-1] = labels[:, 1:]
        cases = (
            (OnPolicyKDLoss, dict(), {'prompt_length': 3, 'completion_mask': labels[:, 3:] != -100}),
            (OffPolicyKDLoss, dict(), {'labels': labels}),
            (OffPolicyKDLoss, {'shift_labels': False}, {'labels': aligned_labels}),
        )
        self.student_logits.requires_grad_()
        self.teacher_logits.requires_grad_()
        for kl_type in ('forward', 'reverse'):
            first = self._manual_kl([(0, 3), (0, 4), (0, 5)], kl_type)
            second = self._manual_kl([(1, 4)], kl_type)
            for normalization, expected in (('sequence', (first + second) / 2), ('token', (3 * first + second) / 4)):
                expected_grad, = torch.autograd.grad(expected, self.student_logits, retain_graph=True)
                for cls, kwargs, targets in cases:
                    with self.subTest(loss=cls.__name__, kwargs=kwargs, kl=kl_type, normalization=normalization):
                        criterion = cls(kl_type=kl_type, normalization=normalization, **kwargs)
                        loss = self._compute_loss(criterion, targets)
                        torch.testing.assert_close(loss, expected)
                        grad, teacher_grad = torch.autograd.grad(
                            loss, (self.student_logits, self.teacher_logits), allow_unused=True
                        )
                        torch.testing.assert_close(grad, expected_grad)
                        self.assertIsNone(teacher_grad)
                        if normalization == 'sequence':
                            default = self._compute_loss(cls(kl_type=kl_type, **kwargs), targets)
                            self.assertTrue(torch.equal(default, loss))

    def test_sequence_normalization_skips_empty_responses(self):
        criterion = OffPolicyKDLoss(normalization='sequence')
        labels = torch.full((self.batch_size, self.seq_len), -100)
        labels[0, 2] = 1
        loss = self._compute_loss(criterion, {'labels': labels})
        torch.testing.assert_close(loss, self._manual_kl([(0, 2)], 'forward'))

    def test_off_policy_scores_positions_with_labels(self):
        labels = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        labels[:, :self.prompt_length] = -100
        labels[1, -2:] = -100
        scored_pairs = [
            (b, t) for b in range(self.batch_size) for t in range(1, self.seq_len) if labels[b, t] != -100
        ]
        for kl_type in ('forward', 'reverse'):
            loss = self._compute_loss(OffPolicyKDLoss(kl_type=kl_type, normalization='token'), {'labels': labels})
            assert torch.allclose(loss, self._manual_kl(scored_pairs, kl_type), atol=1e-6)

    def test_reverse_kl_gradient_is_finite_for_underflowing_student_probabilities(self):
        labels = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        student_logits = self.student_logits.clone()
        # exp(-120) underflows to 0 in fp32, like T5's never-trained vocabulary rows after fine-tuning
        student_logits[..., -1] -= 120.0
        student_logits.requires_grad_(True)
        for normalization in ('token', 'sequence'):
            criterion = OffPolicyKDLoss(kl_type='reverse', normalization=normalization)
            loss = self._compute_loss(criterion, {'labels': labels}, student_logits=student_logits)
            grad, = torch.autograd.grad(loss, student_logits)
            assert torch.isfinite(loss)
            assert torch.isfinite(grad).all()

    def test_off_policy_custom_label_key_and_ignore_index(self):
        labels = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        labels[:, :self.prompt_length] = -1
        default_labels = labels.masked_fill(labels == -1, -100)
        criterion = OffPolicyKDLoss(label_key='target_ids', ignore_index=-1)
        loss = self._compute_loss(criterion, {'target_ids': labels})
        expected_loss = self._compute_loss(OffPolicyKDLoss(), {'labels': default_labels})
        assert torch.equal(loss, expected_loss)

    def test_off_policy_without_shift_scores_logits_at_label_positions(self):
        labels = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        labels[1, -2:] = -100
        # Unshifted labels: logits[:, t] is scored against labels[:, t], i.e. the scored element t + 1 below
        scored_pairs = [
            (b, t + 1) for b in range(self.batch_size) for t in range(self.seq_len) if labels[b, t] != -100
        ]
        for kl_type in ('forward', 'reverse'):
            criterion = OffPolicyKDLoss(kl_type=kl_type, shift_labels=False, normalization='token')
            loss = self._compute_loss(criterion, {'labels': labels})
            assert torch.allclose(loss, self._manual_kl(scored_pairs, kl_type), atol=1e-6)

    def test_teacher_temperature_scales_teacher_logits_only(self):
        labels = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        temperature = 0.1
        loss = self._compute_loss(OffPolicyKDLoss(teacher_temperature=temperature), {'labels': labels})
        expected_loss = self._compute_loss(
            OffPolicyKDLoss(), {'labels': labels}, teacher_logits=self.teacher_logits / temperature
        )
        assert torch.equal(loss, expected_loss)

    def test_on_policy_scores_masked_completion_only(self):
        completion_mask = torch.ones(self.batch_size, self.seq_len - self.prompt_length, dtype=torch.bool)
        completion_mask[0, -1] = False
        targets = {'prompt_length': self.prompt_length, 'completion_mask': completion_mask}
        scored_pairs = [
            (b, self.prompt_length + t) for b in range(self.batch_size)
            for t in range(completion_mask.shape[1]) if completion_mask[b, t]
        ]
        for kl_type in ('forward', 'reverse'):
            loss = self._compute_loss(OnPolicyKDLoss(kl_type=kl_type, normalization='token'), targets)
            assert torch.allclose(loss, self._manual_kl(scored_pairs, kl_type), atol=1e-6)

    def test_on_policy_ignores_logits_before_last_prompt_position(self):
        completion_mask = torch.ones(self.batch_size, self.seq_len - self.prompt_length, dtype=torch.bool)
        targets = {'prompt_length': self.prompt_length, 'completion_mask': completion_mask}
        perturbed_student_logits = self.student_logits.clone()
        perturbed_student_logits[:, :self.prompt_length - 1] += 10.0
        loss = self._compute_loss(OnPolicyKDLoss(), targets)
        perturbed_loss = self._compute_loss(OnPolicyKDLoss(), targets, student_logits=perturbed_student_logits)
        assert torch.equal(loss, perturbed_loss)

    def test_forward_kl_gradient_flows_to_student_only(self):
        student_logits = self.student_logits.clone().requires_grad_()
        teacher_logits = self.teacher_logits.clone().requires_grad_()
        labels = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        for kl_type in ('forward', 'reverse'):
            student_logits.grad = None
            loss = self._compute_loss(
                OffPolicyKDLoss(kl_type=kl_type), {'labels': labels}, student_logits, teacher_logits
            )
            loss.backward()
            assert student_logits.grad is not None and student_logits.grad.abs().sum() > 0
            assert teacher_logits.grad is None

    def test_nothing_to_score_returns_differentiable_zero(self):
        student_logits = self.student_logits.clone().requires_grad_()
        labels = torch.full((self.batch_size, self.seq_len), -100)
        for normalization in ('token', 'sequence'):
            criterion = OffPolicyKDLoss(normalization=normalization)
            loss = self._compute_loss(criterion, {'labels': labels}, student_logits=student_logits)
            grad, = torch.autograd.grad(loss, student_logits)
            assert loss.item() == 0.0
            assert torch.equal(grad, torch.zeros_like(student_logits))

    def test_logits_are_taken_from_model_output_attribute(self):
        class CausalLMOutput:
            def __init__(self, logits):
                self.logits = logits

        labels = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        criterion = OffPolicyKDLoss()
        loss = self._compute_loss(
            criterion, {'labels': labels}, CausalLMOutput(self.student_logits), CausalLMOutput(self.teacher_logits)
        )
        assert torch.equal(loss, self._compute_loss(criterion, {'labels': labels}))

    def test_registered_as_mid_level_losses(self):
        for key, cls in (('OnPolicyKDLoss', OnPolicyKDLoss), ('OffPolicyKDLoss', OffPolicyKDLoss)):
            criterion = get_mid_level_loss({'key': key, 'kwargs': {'kl_type': 'reverse'}})
            assert type(criterion) is cls
            assert criterion.kl_type == 'reverse'
