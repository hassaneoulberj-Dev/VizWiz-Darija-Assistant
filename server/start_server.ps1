[CmdletBinding()]
param([ValidateSet('','blip','cnn_lstm','distillation')][string]$VisualModel='')
# [CmdletBinding()] : un parametre inconnu provoque une erreur au lieu d'etre ignore en silence.
$ErrorActionPreference = 'Stop'

# --- configuration.json ---------------------------------------------------------------
$fichierConfig = Join-Path $PSScriptRoot 'configuration.json'
if (-not (Test-Path -LiteralPath $fichierConfig)) { throw "configuration.json introuvable dans $PSScriptRoot." }
try {
    $config = Get-Content -LiteralPath $fichierConfig -Raw -Encoding UTF8 | ConvertFrom-Json
} catch {
    throw "configuration.json illisible : $($_.Exception.Message) Verifier les virgules, les guillemets et les chemins (utiliser / ou \\ dans les chemins, jamais un seul \)."
}
foreach ($cle in 'python','port','translation_models','paths') {
    if ($config.PSObject.Properties.Name -notcontains $cle) { throw "configuration.json : la cle '$cle' est absente." }
}

# Les chemins relatifs de configuration.json sont resolus depuis le dossier server/.
function Resolve-CheminConfig([string]$chemin) {
    if (-not $chemin) { return $chemin }
    if ([System.IO.Path]::IsPathRooted($chemin)) { return $chemin }
    $complet = Join-Path $PSScriptRoot $chemin
    if (Test-Path -LiteralPath $complet) { return (Resolve-Path -LiteralPath $complet).Path }
    return $complet
}
if (-not $VisualModel) { $VisualModel = [string]$config.visual_model }
if (@('blip','cnn_lstm','distillation') -notcontains $VisualModel) {
    throw "Modele visuel '$VisualModel' invalide. Valeurs possibles : blip, cnn_lstm, distillation."
}
$poids = Resolve-CheminConfig ([string]$config.paths.$VisualModel)
if (-not $poids) { throw "configuration.json : paths.$VisualModel est vide." }
if (-not (Test-Path -LiteralPath $poids)) { throw "Dossier du modele '$VisualModel' introuvable : $poids. Corriger paths.$VisualModel dans configuration.json." }
$python = Resolve-CheminConfig ([string]$config.python)
if (-not (Test-Path -LiteralPath $python)) { throw "Python introuvable : $python. Corriger 'python' dans configuration.json." }
$modeles = @($config.translation_models | ForEach-Object { [string]$_ } | Where-Object { $_ })
if ($modeles.Count -eq 0) { throw "configuration.json : translation_models est vide." }

# Traducteur : 'terjman' (local, defaut) ou 'gemini' (comportement V2)
$traducteur = 'terjman'
if ($config.PSObject.Properties.Name -contains 'translator') { $traducteur = [string]$config.translator }
if (@('terjman','gemini') -notcontains $traducteur) { throw "translator '$traducteur' invalide. Valeurs possibles : terjman, gemini." }
$terjman = ''
if ($traducteur -eq 'terjman') {
    $terjman = Resolve-CheminConfig ([string]$config.paths.terjman)
    if (-not $terjman) { throw "configuration.json : paths.terjman est vide." }
    if (-not (Test-Path -LiteralPath (Join-Path $terjman 'model.safetensors'))) {
        throw "Modele Terjman introuvable : $terjman (model.safetensors absent). Corriger paths.terjman dans configuration.json."
    }
}

# Voix : liste 'tts_models' (essayes dans l'ordre) ou, a defaut, l'ancienne cle 'tts_model'.
$voix = @()
if ($config.PSObject.Properties.Name -contains 'tts_models') { $voix = @($config.tts_models | ForEach-Object { [string]$_ } | Where-Object { $_ }) }
if (($voix.Count -eq 0) -and ($config.PSObject.Properties.Name -contains 'tts_model')) { $voix = @([string]$config.tts_model) }
if ($voix.Count -eq 0) { throw "configuration.json : 'tts_models' (ou 'tts_model') est absent ou vide." }

$env:PYTHONUTF8 = '1'
$env:GEMINI_TEXT_MODELS = ($modeles -join ',')
$env:GEMINI_TTS_MODEL = $voix[0]
$env:GEMINI_TTS_MODELS = ($voix -join ',')

# --- cle Gemini : lue dans le presse-papiers (la saisie masquee ne recoit qu'un caractere) ----
$cleBrute = $env:GEMINI_API_KEY
if (-not $cleBrute) {
    for ($essai = 1; ($essai -le 2) -and (-not $cleBrute); $essai++) {
        Write-Host 'Copiez votre cle Gemini (Ctrl+C dans Google AI Studio), puis appuyez sur Entree ici.'
        [void](Read-Host)
        try { $presse = (Get-Clipboard -Raw).Trim() } catch { $presse = '' }
        if ($presse -and ($presse.Length -ge 20) -and ($presse.Length -le 200) -and ($presse -notmatch '\s')) {
            $cleBrute = $presse
            try { Set-Clipboard -Value $null } catch { }
        } else {
            Write-Host 'Le presse-papiers ne contient pas une cle valide. Recommencer la copie.'
        }
    }
}
if (-not $cleBrute) {
    Write-Host 'Dernier recours : saisie visible (la cle sera affichee a l ecran).'
    $cleBrute = (Read-Host 'Collez la cle').Trim()
}
if (-not $cleBrute) {
    if ($traducteur -eq 'terjman') { Write-Host 'Aucune cle : le serveur demarre SANS audio (textes anglais et darija seulement).' }
    else { throw 'Aucune cle recue.' }
}
if ($cleBrute) {
# Nettoyage minimal : espaces et guillemets autour de la cle. Aucun autre caractere n'est modifie.
$cleNette = ($cleBrute -replace '\s', '').Trim([char]34, [char]39)
if ($cleNette.Length -ne $cleBrute.Length) {
    Write-Host ("Note : {0} espace(s) ou guillemet(s) retire(s)." -f ($cleBrute.Length - $cleNette.Length))
}
$debut = $cleNette.Substring(0, [Math]::Min(3, $cleNette.Length))
Write-Host ("Cle Gemini recue : {0} caractere(s), commence par '{1}'." -f $cleNette.Length, $debut)
if ($cleNette.Length -lt 20) { throw "Cle trop courte ($($cleNette.Length) caracteres) : elle est incomplete ou mal copiee." }
$env:GEMINI_API_KEY = $cleNette
Remove-Variable cleBrute, cleNette
}

# --- lancement ----------------------------------------------------------------------------
Write-Host "Modele visuel : $VisualModel"
Write-Host "Poids         : $poids"
if ($traducteur -eq 'terjman') { Write-Host "Traduction    : Terjman local ($terjman)" }
else { Write-Host ("Traduction    : Gemini " + ($modeles -join '  ->  ') + "   (ordre d'essai)") }
Write-Host ("Voix          : " + ($voix -join '  ->  ') + "   (ordre d'essai)")
$ErrorActionPreference = 'Continue'
$arguments = @((Join-Path $PSScriptRoot 'server.py'), '--model', $poids, '--engine', $VisualModel,
               '--host', '0.0.0.0', '--port', [string]$config.port, '--translation-model', $modeles[0],
               '--translator', $traducteur)
if ($traducteur -eq 'terjman') { $arguments += @('--terjman-model', $terjman) }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Le serveur s'est arrete avec le code $LASTEXITCODE. Lire les messages ci-dessus." }
