<?php

$directory = 'knowledge_base';
$termsMapFile = 'terms_map.json';

$termsMap = json_decode(file_get_contents($termsMapFile), true);

if ($termsMap === null) {
    die("Ошибка чтения JSON файла или неправильный формат.\n");
}

$rii = new RecursiveIteratorIterator(
    new RecursiveDirectoryIterator(__DIR__ . 'replace_terms.php/' . $directory)
);

foreach ($rii as $file) {
    $filePath = $file->getPathname();
    if ($file->isDir()) {
        continue;
    }

    $content = file_get_contents($filePath);
    foreach ($termsMap as $oldTerm => $newTerm) {
        $content = str_ireplace($oldTerm, $newTerm, $content);
    }

    file_put_contents($filePath, $content);

    echo "Обработан файл: $filePath\n";
}

echo "Заменa завершена.\n";
