/**
 * node scripts/export-lens-audit.mjs <trusted-dataset-release-checkout> <output-directory>
 *
 * Replay the dataset owner's evaluator with just its Area boundary removed.
 * The exported requirements are a diagnostic. They never change the released mask.
 */
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync} from 'node:fs';
import {createRequire, registerHooks} from 'node:module';
import {resolve, sep} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const json = path => JSON.parse(readFileSync(path, 'utf8'));
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const prefix = 'http://edugraph.io/edu/';

function verifySource(root, source) {
    const git = (...args) => execFileSync('git', ['--no-optional-locks', '-c', 'core.fsmonitor=false', ...args],
        {cwd: root, encoding: 'utf8'}).trim();
    assert.match(source, /^[a-f0-9]{40}$/);
    assert.equal(git('rev-parse', 'HEAD'), source, 'Checkout differs from release source');
    assert.equal(git('status', '--porcelain', '--', 'src', 'package.json', 'package-lock.json',
        'data/release/shared-evidence.sha256'), '', 'Release evaluator or evidence pins have local changes');
}

async function loadEvaluator(root) {
    // The owner's sources include type-only imports without the type keyword.
    // Resolve its pinned compiler and erase types in memory, without a second build.
    const fromOwner = createRequire(resolve(root, 'package.json'));
    const ts = fromOwner('typescript');
    const source = pathToFileURL(resolve(root, 'src')).href + '/';
    const hook = registerHooks({
        load(url, context, next) {
            if (!url.startsWith(source) || !url.endsWith('.ts')) return next(url, context);
            const fileName = fileURLToPath(url);
            const {outputText} = ts.transpileModule(readFileSync(fileName, 'utf8'), {
                fileName, compilerOptions: {module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2023}
            });
            return {format: 'module', source: outputText, shortCircuit: true};
        }
    });
    try {
        const owner = module => import(source + 'lib/' + module + '.ts');
        const {Area, bundledContext} = fromOwner('edugraph-ts/generated');
        const {compileLabelDependencyGraph, createLabelDependencyEvaluator} = await owner('label-dependencies');
        const {dependencyAuditResolvedAreas} = await owner('label-dependency-audit');
        const {assessLabelDependencyCoverage, LABEL_DEPENDENCY_COVERAGE_HASH} = await owner('label-dependency-coverage');
        const {labelLensRegistry} = await owner('label-lenses');
        const {supervisionBinding} = await owner('lens-supervision-release');
        const allAreasWithin = Object.values(Area).filter(iri => bundledContext.isLabelEligible(iri)).sort();
        const audit = createLabelDependencyEvaluator({...compileLabelDependencyGraph(), context: {allAreasWithin}});
        return {audit, dependencyAuditResolvedAreas, assessLabelDependencyCoverage, labelLensRegistry,
            supervisionBinding, policyHash: LABEL_DEPENDENCY_COVERAGE_HASH};
    } finally {
        hook.deregister();
    }
}

function readEvidence(root, pin) {
    assert.match(pin, /^[a-f0-9]{64}$/);
    assert.equal(readFileSync(resolve(root, 'data/release/shared-evidence.sha256'), 'utf8').trim(), pin);
    const bytes = readFileSync(resolve(root, 'out/.shared-evidence/manifests', pin + '.json'));
    assert.equal(sha256(bytes), pin, 'Evidence digest mismatch');
    const {samples} = JSON.parse(bytes);
    const owners = new Map();
    for (const sample of samples) {
        assert(['train', 'val'].includes(sample.split));
        const key = (sample.split === 'train' ? 'train/' : 'validation/') + sample.row.file_name;
        assert(!owners.has(key), 'Duplicate owner for ' + key);
        owners.set(key, sample);
    }
    return owners;
}

function readMetadata(dataset) {
    const metadata = new Map();
    for (const split of ['train', 'validation']) {
        const lines = readFileSync(resolve(dataset, split, 'metadata.jsonl'), 'utf8').trimEnd().split('\n');
        for (const line of lines) {
            const entry = JSON.parse(line);
            const key = split + '/' + entry.file_name;
            assert(!metadata.has(key), 'Duplicate public metadata for ' + key);
            metadata.set(key, entry);
        }
    }
    return metadata;
}

function inactiveRequirements(evaluator, labels, areas, active, families) {
    const result = evaluator.evaluate(labels, areas);
    assert.equal(result.context.status, 'eligible', 'Counterfactual has unresolved Areas');
    assert.deepEqual(result.errors, []);
    // These are the facet aliases in the owner's coverage decision. Exemptions
    // have already been applied by the evaluator before it emits assessments.
    const aliases = {concreteFrame: 'referenceFrames', fractionMagnitude: 'numberKind'};
    const rules = new Map();
    for (const {facet, ruleId, status} of result.assessments) {
        const family = aliases[facet] ?? facet;
        assert(Object.hasOwn(families, family), 'Unknown assessment facet ' + facet);
        if (active.includes(family)) continue;
        assert.equal(status, 'missing', 'A supplied requirement cannot be inactive');
        if (!rules.has(family)) rules.set(family, new Set());
        rules.get(family).add(ruleId);
    }
    return Object.fromEntries([...rules.keys()].sort().map(key => [key, [...rules.get(key)].sort()]));
}

function validationRows(root, dataset, sidecar, evaluator, families) {
    const owners = readEvidence(root, sidecar.evidence_sha256);
    const metadata = readMetadata(dataset);
    const rows = [];
    let previous = '';
    for (const {split, file_name, active_lens_ids: active} of sidecar.rows) {
        const key = split + '/' + file_name;
        assert(key > previous && metadata.has(key) && owners.has(key), 'Unexpected or duplicate image ' + key);
        previous = key;
        const {row, image} = owners.get(key);
        const solution = row.mode === 'solution';
        assert(solution || row.mode === 'question');
        assert.deepEqual(metadata.get(key), {file_name, solution, labels: row.labels}, 'Gold mismatch for ' + key);
        const labels = row.labels.map(name => prefix + name);
        const {areas, issues} = evaluator.dependencyAuditResolvedAreas(row);
        const checked = evaluator.assessLabelDependencyCoverage({kind: 'sample', generatorId: row.generator,
            viewId: row.view, resolvedAreas: areas, labels, issues});
        assert.deepEqual(checked.failures, [], 'Owner supervision failed for ' + key);
        assert.deepEqual(active, checked.activeLensIds, 'Released mask mismatch for ' + key);
        if (split !== 'validation') continue;
        const path = realpathSync(resolve(dataset, key));
        assert(path.startsWith(resolve(dataset, 'validation') + sep) && path.endsWith('.png'));
        const image_sha256 = sha256(readFileSync(path));
        assert.equal(image_sha256, image.sha256, 'PNG mismatch for ' + key);
        const required = inactiveRequirements(evaluator.audit, labels, areas, active, families);
        rows.push({file_name, image_sha256, solution, gold: [...row.labels].sort(), active, required});
    }
    assert.equal(sidecar.rows.length, metadata.size, 'Incomplete metadata coverage');
    assert.equal(sidecar.rows.length, owners.size, 'Incomplete physical evidence coverage');
    assert(rows.length, 'Empty validation set');
    return rows;
}

async function exportAudit(root, directory) {
    const dataset = realpathSync(resolve(root, 'out/dataset'));
    const manifest = json(resolve(dataset, 'release-manifest.json'));
    verifySource(root, manifest.sourceSha);
    const evaluator = await loadEvaluator(root);
    const catalogPath = resolve(dataset, 'label-lenses.json');
    const sidecarPath = resolve(dataset, 'lens-supervision.json');
    const binding = evaluator.supervisionBinding(catalogPath, sidecarPath);
    assert.deepEqual(binding, manifest.lensSupervision, 'Supervision differs from release manifest');
    assert.equal(binding.policyHash, evaluator.policyHash, 'Owner coverage policy mismatch');
    const catalog = json(catalogPath);
    assert.equal(catalog.source.sha, manifest.sourceSha);
    assert.equal(catalog.dataset.revision, manifest.release);
    assert.equal(catalog.ontology.version, manifest.ontologyVersion);
    assert.equal(catalog.ontology.package, 'edugraph-ts');
    const ontology = json(resolve(root, 'node_modules/edugraph-ts/package.json')).version;
    assert.equal(manifest.ontologyVersion, 'v' + ontology);
    assert.equal(catalog.lens_policy_hash, evaluator.labelLensRegistry.policyHash);
    assert.deepEqual(catalog.catalog, evaluator.labelLensRegistry.snapshot);
    const families = Object.fromEntries(catalog.catalog.lenses.map(({id, members}) =>
        [id, members.map(iri => {
            assert(iri.startsWith(prefix));
            return iri.slice(prefix.length);
        }).sort()]));
    const rows = validationRows(root, dataset, json(sidecarPath), evaluator, families);
    const output = {version: 1, release: manifest.release, source: manifest.sourceSha, ontology,
        supervision_sha256: binding.sha256, catalog_sha256: binding.catalog.sha256,
        policy_hash: binding.policyHash, audit_policy_hash: evaluator.audit.policyHash,
        evidence_sha256: binding.evidenceSha256, families, rows};
    const path = resolve(directory, binding.sha256 + '.json');
    const bytes = JSON.stringify(output) + '\n';
    mkdirSync(directory, {recursive: true});
    if (existsSync(path)) assert(readFileSync(path, 'utf8') === bytes, 'Different audit already exists at ' + path);
    else writeFileSync(path, bytes, {flag: 'wx'});
    console.log(JSON.stringify({path, sha256: sha256(bytes), validation: rows.length}));
}

try {
    if (process.argv.length !== 4) {
        throw new Error('Usage: node scripts/export-lens-audit.mjs <release-checkout> <output-directory>');
    }
    await exportAudit(realpathSync(process.argv[2]), resolve(process.argv[3]));
} catch (error) {
    console.error(error.message);
    process.exitCode = 1;
}
